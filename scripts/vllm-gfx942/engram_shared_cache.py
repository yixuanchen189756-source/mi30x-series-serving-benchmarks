"""Build and validate shared raw DeepSeek-V4.1 Engram embedding and scale files."""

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
FORMAT = "deepseek-v41-engram-raw"
MANIFEST = "manifest.json"
LAYERS = (1, 14)
DTYPES = {"weight": "F8_E4M3", "scale": "F8_E8M0"}
BLOCK_COLUMNS = 32
CHUNK_SIZE = 16 * 1024 * 1024
MAX_HEADER_SIZE = 100_000_000


@dataclass(frozen=True)
class Tensor:
    name: str
    checkpoint: str
    filename: str
    dtype: str
    shape: tuple[int, int]
    offset: int
    size: int

    def metadata(self) -> dict:
        return {
            "filename": self.filename,
            "tensor_name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "size_bytes": self.size,
        }


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_object(raw: bytes, path: Path) -> dict:
    try:
        result = json.loads(raw, object_pairs_hook=_unique_keys)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def _regular_file(info: os.stat_result, path: Path) -> None:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular file: {path}")


def table_identity(info: os.stat_result) -> dict:
    """Identify a cache file even if registering its writable pages updates timestamps."""
    return {"device": info.st_dev, "inode": info.st_ino, "size_bytes": info.st_size}


def _source_identity(info: os.stat_result) -> dict:
    return {**table_identity(info), "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}


def _read_header(path: Path, expected: dict) -> tuple[dict, int]:
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        _regular_file(info, path)
        if _source_identity(info) != expected:
            raise ValueError(f"Checkpoint changed while reading: {path}")
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= min(MAX_HEADER_SIZE, info.st_size - 8):
            raise ValueError(f"Invalid safetensors header size: {path}")
        raw = handle.read(length)
    if len(raw) != length:
        raise ValueError(f"Truncated safetensors header: {path}")
    if not raw.startswith(b"{"):
        raise ValueError(f"Invalid safetensors header: {path}")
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


def _checkpoint_plan(model_dir: Path) -> tuple[dict[str, dict[str, Tensor]], dict]:
    config_path = model_dir / "config.json"
    index_path = model_dir / "model.safetensors.index.json"
    config_raw, index_raw = config_path.read_bytes(), index_path.read_bytes()
    config = _json_object(config_raw, config_path)
    index = _json_object(index_raw, index_path)
    text = config.get("text_config")
    quant = config.get("quantization_config")
    weights = index.get("weight_map")
    if (config.get("model_type") != "deepseek_v41" or not isinstance(text, dict)
            or text.get("engram_layer_ids") != list(LAYERS) or not isinstance(weights, dict)):
        raise ValueError("Expected a DeepSeek-V4.1 checkpoint with Engram layers 1 and 14")
    rows = text.get("engram_num_embeddings")
    columns = text.get("engram_head_dim")
    if (not isinstance(rows, list) or len(rows) != len(LAYERS)
            or any(type(value) is not int or value < 1 for value in rows)
            or type(columns) is not int or columns < 1 or columns % BLOCK_COLUMNS
            or not isinstance(quant, dict) or quant.get("weight_block_size") != [32, BLOCK_COLUMNS]
            or quant.get("scale_fmt") != "ue8m0"):
        raise ValueError("Invalid Engram embedding geometry or FP8 scale format in checkpoint config")

    layer_tensors = {}
    checkpoint_files = {}
    headers = {}
    expected_names = {f"layers.{layer}.engram.embed.{kind}" for layer in LAYERS for kind in DTYPES}
    if {name for name in weights if ".engram.embed." in name} != expected_names:
        raise ValueError("Expected only the weight and scale tensors for each configured Engram embedding")
    for layer, layer_rows in zip(LAYERS, rows, strict=True):
        tensors = {}
        for kind, dtype in DTYPES.items():
            name = f"layers.{layer}.engram.embed.{kind}"
            filename = weights[name]
            if not isinstance(filename, str):
                raise ValueError(f"Missing safetensors path for {name}")
            relative = Path(filename)
            if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".safetensors":
                raise ValueError(f"Invalid safetensors path for {name}: {filename}")
            filename = relative.as_posix()
            path = model_dir / filename
            if filename not in headers:
                info = path.stat()
                _regular_file(info, path)
                checkpoint_files[filename] = _source_identity(info)
                headers[filename] = _read_header(path, checkpoint_files[filename])
            header, data_start = headers[filename]
            spec = header.get(name)
            width = columns if kind == "weight" else columns // BLOCK_COLUMNS
            shape = (layer_rows, width)
            actual_shape = spec.get("shape") if isinstance(spec, dict) else None
            if (actual_shape != list(shape) or any(type(size) is not int for size in actual_shape)
                    or spec.get("dtype") != dtype):
                raise ValueError(f"Expected {dtype} shape {shape} for {name} in {path}")
            start, end = spec["data_offsets"]
            if end - start != layer_rows * width:
                raise ValueError(f"Unexpected byte count for {name} in {path}")
            tensors[kind] = Tensor(name, filename, f"engram-{layer}.{kind}.bin", dtype,
                                   shape, data_start + start, end - start)
        layer_tensors[str(layer)] = tensors

    source = {
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "index_sha256": hashlib.sha256(index_raw).hexdigest(),
        "checkpoint_files": checkpoint_files,
    }
    return layer_tensors, source


def load_cache(cache_dir: Path, model_dir: Path) -> dict:
    """Check the published metadata, file identity and current checkpoint without reading tensor bytes."""
    path = cache_dir / MANIFEST
    manifest = _json_object(path.read_bytes(), path)
    tensors, source = _checkpoint_plan(model_dir)
    tables = manifest.get("tables")
    if (manifest.get("schema_version") != SCHEMA or manifest.get("format") != FORMAT
            or manifest.get("source") != source or not isinstance(tables, dict)
            or tables.keys() != tensors.keys()):
        raise ValueError("Shared Engram cache does not match the current DeepSeek checkpoint")
    for layer, expected in tensors.items():
        loaded = tables[layer]
        if not isinstance(loaded, dict) or loaded.keys() != expected.keys():
            raise ValueError(f"Shared Engram cache has incorrect tensor entries for layer {layer}")
        for kind, tensor in expected.items():
            record = loaded[kind]
            if (not isinstance(record, dict)
                    or any(record.get(key) != value for key, value in tensor.metadata().items())
                    or not isinstance(record.get("sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
                raise ValueError(f"Invalid shared Engram manifest entry for {tensor.name}")
            table = cache_dir / tensor.filename
            info = table.lstat()
            _regular_file(info, table)
            if (info.st_size != tensor.size or table_identity(info) != record.get("identity")
                    or not info.st_mode & stat.S_IWUSR):
                raise ValueError(f"Shared Engram file is incomplete, replaced, or not writable: {table}")
    return manifest


def _copy_tensor(model_dir: Path, stage: Path, tensor: Tensor, source: dict) -> dict:
    path = model_dir / tensor.checkpoint
    identity = source["checkpoint_files"][tensor.checkpoint]
    digest = hashlib.sha256()
    with path.open("rb") as handle, (stage / tensor.filename).open("xb") as output:
        if _source_identity(os.fstat(handle.fileno())) != identity:
            raise ValueError(f"Checkpoint changed while copying: {path}")
        os.fchmod(output.fileno(), 0o660)
        handle.seek(tensor.offset)
        remaining = tensor.size
        while remaining:
            block = handle.read(min(CHUNK_SIZE, remaining))
            if not block:
                raise ValueError(f"Truncated checkpoint payload: {path}")
            output.write(block)
            digest.update(block)
            remaining -= len(block)
        if _source_identity(os.fstat(handle.fileno())) != identity:
            raise ValueError(f"Checkpoint changed while copying: {path}")
        output.flush()
        os.fsync(output.fileno())
        return {**tensor.metadata(), "identity": table_identity(os.fstat(output.fileno())),
                "sha256": digest.hexdigest()}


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
        tensors, source = _checkpoint_plan(model_dir)
        with TemporaryDirectory(prefix=f".{cache_dir.name}.build-", dir=parent) as temporary:
            stage = Path(temporary) / "cache"
            stage.mkdir()
            tables = {}
            for layer, entries in tensors.items():
                tables[layer] = {kind: _copy_tensor(model_dir, stage, tensor, source)
                                 for kind, tensor in entries.items()}
            manifest = {"schema_version": SCHEMA, "format": FORMAT, "tables": tables, "source": source}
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
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out-dir", type=Path, help="Build the cache or reuse a verified cache at this path.")
    action.add_argument("--inspect", action="store_true", help="Read checkpoint metadata without copying tensors.")
    args = parser.parse_args()
    if args.inspect:
        tensors, _ = _checkpoint_plan(args.model_dir)
        tables = {layer: {kind: tensor.metadata() for kind, tensor in entries.items()}
                  for layer, entries in tensors.items()}
        result = {"model_dir": str(args.model_dir.resolve())}
    else:
        tables = build_cache(args.model_dir, args.out_dir)["tables"]
        result = {"cache_dir": str(args.out_dir.resolve())}
    result["size_bytes"] = sum(entry["size_bytes"] for layer in tables.values() for entry in layer.values())
    result["tables"] = tables
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
