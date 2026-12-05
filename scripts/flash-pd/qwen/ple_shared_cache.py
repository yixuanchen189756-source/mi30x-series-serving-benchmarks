"""Build and verify a host-shared raw FP8 Qwen4Exp PLE embedding table."""

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
from tempfile import TemporaryDirectory


SCHEMA = 1
DTYPE = "F8_E4M3"
TABLE = "table.fp8"
MANIFEST = "manifest.json"
SHARD_NAME = re.compile(r"(?P<table>(?:.*\.)?ngram_embedding)\.shard_(?P<number>0|[1-9][0-9]*)\.weight")
CHUNK_SIZE = 16 * 1024 * 1024
MAX_HEADER_SIZE = 100_000_000


def _unique_keys(items):
    data = {}
    for key, value in items:
        if key in data:
            raise ValueError(f"Duplicate JSON key: {key}")
        data[key] = value
    return data


def _json_object(raw: bytes, label: Path) -> dict:
    try:
        result = json.loads(raw, object_pairs_hook=_unique_keys)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {label}")
    return result


def _regular_file(info: os.stat_result, path: Path) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {path}")


def _identity(info: os.stat_result) -> dict:
    return {
        "size_bytes": info.st_size,
        "device": info.st_dev,
        "inode": info.st_ino,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
    }


def table_identity(info: os.stat_result) -> dict:
    # Registering shared writable pages can update inode timestamps.
    return {"device": info.st_dev, "inode": info.st_ino, "size_bytes": info.st_size}


def _checkpoint_source(model_dir: Path) -> tuple[str, list[tuple[str, str]], dict]:
    config_file = model_dir / "config.json"
    index_file = model_dir / "model.safetensors.index.json"
    config_raw, index_raw = config_file.read_bytes(), index_file.read_bytes()
    config = _json_object(config_raw, config_file)
    text_config = config.get("text_config", config)
    index = _json_object(index_raw, index_file)
    count = text_config.get("split_ngram_parts") if isinstance(text_config, dict) else None
    weights = index.get("weight_map")
    if type(count) is not int or count < 1 or not isinstance(weights, dict):
        raise ValueError("Qwen checkpoint must declare split_ngram_parts and a safetensors weight map")

    tables = set()
    parts = {}
    for name, filename in weights.items():
        if f".{name}".endswith(".ngram_embedding.weight"):
            raise ValueError(f"Expected sequential PLE shards, found an unsharded table: {name}")
        if ".ngram_embedding.shard_" not in f".{name}" or not name.endswith(".weight"):
            continue
        match = SHARD_NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"Malformed PLE shard name: {name}")
        if not isinstance(filename, str):
            raise ValueError(f"No safetensors file for {name}")
        path = Path(filename)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".safetensors":
            raise ValueError(f"Invalid safetensors path for {name}: {filename}")
        tables.add(match["table"])
        parts[int(match["number"])] = (name, path.as_posix())

    if len(tables) != 1:
        raise ValueError("Expected one sharded PLE embedding table")
    if len(parts) != count or sorted(parts) != list(range(count)):
        raise ValueError(f"Expected exactly {count} sequential PLE embedding shards starting at zero")
    ordered = list(parts[number] for number in range(count))
    files = {}
    for filename in sorted({filename for _, filename in ordered}):
        path = model_dir / filename
        info = path.stat()
        _regular_file(info, path)
        files[filename] = _identity(info)
    fingerprint = {
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "index_sha256": hashlib.sha256(index_raw).hexdigest(),
        "checkpoint_files": files,
    }
    return tables.pop() + ".weight", ordered, fingerprint


def _read_header(path: Path, expected_info: dict) -> tuple[dict, int]:
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        _regular_file(info, path)
        if _identity(info) != expected_info:
            raise ValueError(f"Checkpoint changed while building: {path}")
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= min(MAX_HEADER_SIZE, info.st_size - 8):
            raise ValueError(f"Invalid safetensors header size: {path}")
        raw = handle.read(length)
    if len(raw) != length:
        raise ValueError(f"Truncated safetensors header: {path}")
    header = _json_object(raw, path)
    data_start = 8 + length
    data_size = info.st_size - data_start
    offsets = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        bounds = entry.get("data_offsets") if isinstance(entry, dict) else None
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(value) is not int for value in bounds)
                or not 0 <= bounds[0] <= bounds[1] <= data_size):
            raise ValueError(f"Invalid safetensors data offsets for {name} in {path}")
        offsets.append(tuple(bounds))
    cursor = 0
    for start, end in sorted(offsets):
        if start != cursor:
            raise ValueError(f"Overlapping or incomplete safetensors payload: {path}")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"Unindexed safetensors data: {path}")
    return header, data_start


@dataclass(frozen=True)
class Part:
    filename: str
    offset: int
    size: int
    rows: int
    columns: int


def _read_parts(model_dir: Path, shards: list[tuple[str, str]], source: dict) -> list[Part]:
    headers = {}
    parts = []
    for name, filename in shards:
        path = model_dir / filename
        if filename not in headers:
            headers[filename] = _read_header(path, source["checkpoint_files"][filename])
        header, data_start = headers[filename]
        spec = header.get(name)
        if not isinstance(spec, dict) or spec.get("dtype") != DTYPE:
            raise ValueError(f"Expected {DTYPE} for {name} in {path}")
        shape = spec.get("shape")
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(size) is not int or size < 1 for size in shape)):
            raise ValueError(f"Expected a nonempty row-major matrix for {name} in {path}")
        rows, cols = shape
        start, end = spec["data_offsets"]
        if end - start != rows * cols or (parts and cols != parts[0].columns):
            raise ValueError(f"Inconsistent PLE shard geometry for {name} in {path}")
        parts.append(Part(filename, data_start + start, end - start, rows, cols))

    shard_rows = (sum(part.rows for part in parts) + len(parts) - 1) // len(parts)
    if any(part.rows != shard_rows for part in parts[:-1]) or parts[-1].rows > shard_rows:
        raise ValueError("PLE checkpoint shards do not match vLLM's contiguous row partition")
    return parts


def load_cache(cache_dir: Path, model_dir: Path) -> dict:
    """Check cache metadata and current checkpoint identity without reading table bytes."""
    manifest_file = cache_dir / MANIFEST
    manifest = _json_object(manifest_file.read_bytes(), manifest_file)
    table_name, _, source = _checkpoint_source(model_dir)
    if (manifest.get("schema_version") != SCHEMA or manifest.get("dtype") != DTYPE
            or manifest.get("tensor_name") != table_name or manifest.get("source") != source):
        raise ValueError("Shared PLE cache does not match the current Qwen checkpoint")
    rows, columns = manifest.get("rows"), manifest.get("columns")
    if (type(rows) is not int or rows < 1 or type(columns) is not int or columns < 1
            or type(manifest.get("size_bytes")) is not int or manifest["size_bytes"] != rows * columns):
        raise ValueError("Invalid shared PLE cache geometry")
    table = cache_dir / TABLE
    info = table.lstat()
    _regular_file(info, table)
    if (info.st_size != manifest["size_bytes"] or table_identity(info) != manifest.get("table")
            or not info.st_mode & stat.S_IWUSR):
        raise ValueError("Shared PLE table is incomplete, replaced, or not writable for host registration")
    return manifest


def _copy_parts(model_dir: Path, table: Path, parts: list[Part], source: dict) -> str:
    digest = hashlib.sha256()
    with table.open("xb") as output:
        os.fchmod(output.fileno(), 0o660)
        for part in parts:
            path = model_dir / part.filename
            with path.open("rb") as handle:
                if _identity(os.fstat(handle.fileno())) != source["checkpoint_files"][part.filename]:
                    raise ValueError(f"Checkpoint changed while copying: {path}")
                handle.seek(part.offset)
                remaining = part.size
                while remaining:
                    block = handle.read(min(CHUNK_SIZE, remaining))
                    if not block:
                        raise ValueError(f"Truncated checkpoint payload: {path}")
                    output.write(block)
                    digest.update(block)
                    remaining -= len(block)
        output.flush()
        os.fsync(output.fileno())
    return digest.hexdigest()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_cache(model_dir: Path, cache_dir: Path) -> dict:
    model_dir = model_dir.resolve(strict=True)
    cache_dir = cache_dir.resolve()
    parent = cache_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / f".{cache_dir.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_dir.exists() and any(cache_dir.iterdir()):
            return load_cache(cache_dir, model_dir)
        table_name, shards, source = _checkpoint_source(model_dir)
        parts = _read_parts(model_dir, shards, source)
        with TemporaryDirectory(prefix=f".{cache_dir.name}.build-", dir=parent) as temporary:
            stage = Path(temporary) / "cache"
            stage.mkdir()
            table = stage / TABLE
            digest = _copy_parts(model_dir, table, parts, source)
            info = table.stat()
            manifest = {
                "schema_version": SCHEMA,
                "tensor_name": table_name,
                "dtype": DTYPE,
                "rows": sum(part.rows for part in parts),
                "columns": parts[0].columns,
                "size_bytes": sum(part.size for part in parts),
                "table": table_identity(info),
                "table_sha256": digest,
                "source": source,
            }
            with (stage / MANIFEST).open("x", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            load_cache(stage, model_dir)
            _sync_directory(stage)
            stage.rename(cache_dir)
            _sync_directory(parent)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_cache(args.model_dir, args.out_dir)
    print(json.dumps({
        "cache_dir": str(args.out_dir.resolve()),
        **{key: manifest[key] for key in ("tensor_name", "rows", "columns", "size_bytes", "table_sha256")},
    }))


if __name__ == "__main__":
    main()
