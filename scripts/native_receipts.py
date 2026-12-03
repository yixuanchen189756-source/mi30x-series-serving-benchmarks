"""Run the pinned official SGLang serving client and record native SSE receipts.

The launcher supplies RAW_AUDIT_DIR. Hashes are prepared before benchmark timing.
"""
from array import array
from collections import Counter
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

from sglang.benchmark import serving

PIN = "b127590c628327abe0b08a53d386acb6589e768e1ca7e396763a86c73f55d068"
N = 200
CONCURRENCY = 64
INPUT = 50000
OUTPUT = 5000


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def token_digest(ids):
    data = array("I", ids)
    if data.itemsize != 4:
        raise RuntimeError("The token manifest expects 32-bit unsigned integers")
    if sys.byteorder != "little":
        data.byteswap()
    return hashlib.sha256(data).hexdigest()


def one(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError("Unexpected official client source near " + before[:70])
    return text.replace(before, after)


def retained_result(result):
    """Retain scalar benchmark metrics and the numeric arrays required for verification."""
    fields = {"backend", "dataset_name", "request_rate", "max_concurrency", "random_input_len",
              "random_output_len", "random_range_ratio", "input_lens", "output_lens", "cached_tokens",
              "duration", "completed", "concurrency", "accept_length", "max_concurrent_requests",
              "max_output_tokens_per_s", "request_throughput", "input_throughput", "output_throughput",
              "total_throughput", "total_input_tokens", "total_output_tokens", "total_output_tokens_retokenized"}
    out = {k:v for k,v in result.items() if k in fields or k.endswith(("_ttft_ms", "_tpot_ms", "_e2e_latency_ms", "_itl_ms"))}
    if out.get("request_rate") == float("inf"):
        out["request_rate"] = "inf"
    return out


class Audit:
    def __init__(self, folder):
        self.folder = folder
        self.lookup = {}
        self.records = []
        self.manifest = []
        self.measured_started = 0

    def dataset(self, original, args, tokenizer, model_id):
        if not (args.backend == "sglang" and args.dataset_name == "random-ids" and args.tokenize_prompt
                and args.random_range_ratio == 1 and not args.disable_stream and not args.disable_ignore_eos
                and args.num_prompts == N and args.random_input_len == INPUT and args.random_output_len == OUTPUT
                and args.max_concurrency == CONCURRENCY and args.output_details and args.seed == 42
                and args.warmup_requests == 1 and not args.flush_cache and args.temperature == 0
                and args.request_rate == float("inf") and not args.extra_request_body):
            raise ValueError("This receipt protocol requires native sglang, random-ids, --tokenize-prompt, "
                             f"{N} x 50000/5000, concurrency {CONCURRENCY}, ratio 1, SSE, ignore_eos and --output-details")
        rows = original(args, tokenizer, model_id)
        for index, row in enumerate(rows):
            ids = row.prompt
            if not isinstance(ids, list) or len(ids) != INPUT or row.prompt_len != INPUT or row.output_len != OUTPUT:
                raise ValueError(f"Unexpected prompt shape at index {index}")
            item = dict(index=index, input_tokens=len(ids), prompt_sha256=token_digest(ids))
            self.lookup[id(ids)] = item
            self.manifest.append(item)
        unique = len({row["prompt_sha256"] for row in self.manifest})
        dump(self.folder / "manifest.json",
             dict(official_module_sha256=PIN, seed=args.seed, tokenizer_vocab_size=tokenizer.vocab_size,
                  prompts=len(rows), unique_prompts=unique, digest_encoding="uint32 little-endian",
                  requests=self.manifest))
        if len(rows) != N or unique != N:
            raise ValueError(f"Dataset has {unique} unique bodies in {len(rows)} rows. Use seed 42.")
        return rows

    def start(self, request):
        meta = self.lookup.get(id(request.prompt))
        # The warmup can use a synthetic prompt. The measured requests use the actual
        # list held by the dataset so their hashes need not be recomputed on dispatch.
        measured = request.output_len == OUTPUT
        if measured and meta is None:
            raise ValueError("Measured native body did not match a manifest object")
        order = self.measured_started if measured else None
        if measured:
            self.measured_started += 1
        return dict(phase="measured" if measured else "warmup", dispatch=order,
                    index=meta["index"] if meta else None, prompt_sha256=meta["prompt_sha256"] if meta else None,
                    requested_input=len(request.prompt), requested_output=request.output_len,
                    started_unix_s=time.time(), done=False, http_status=None)

    def end(self, row, latest, terminal, output):
        terminal = terminal or {}
        latest = latest or {}
        row.update(finished_unix_s=time.time(), server_request_id=terminal.get("id"),
                   actual_input=terminal.get("prompt_tokens"), actual_output=terminal.get("completion_tokens"),
                   latest_reported_output=latest.get("completion_tokens"), cached_tokens=terminal.get("cached_tokens"),
                   finish_reason=terminal.get("finish_reason"), spec_accept_length=terminal.get("spec_accept_length"),
                   spec_verify_ct=terminal.get("spec_verify_ct"),
                   elapsed_s=output.latency, ttft_s=output.ttft, official_success=output.success,
                   official_output=output.output_len, official_error="client_error" if output.error else "")
        self.records.append(row)
        # One small synchronous append per completed request keeps partial runs recoverable.
        with (self.folder / "receipts.jsonl").open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finish(self):
        rows = [r for r in self.records if r["phase"] == "measured"]
        good = []
        for r in rows:
            finish = r["finish_reason"]
            finish_type = finish.get("type") if isinstance(finish, dict) else finish
            if (r["http_status"] == 200 and r["official_success"] and not r["official_error"] and not r.get("error_frame") and r["done"]
                and r["actual_input"] == INPUT and r["actual_output"] == OUTPUT and r["official_output"] == OUTPUT
                and r["server_request_id"] and finish_type == "length"):
                good.append(r)
        indices = [r["index"] for r in rows]
        server_ids = [r["server_request_id"] for r in rows if r["server_request_id"] is not None]
        counts = lambda key: dict(Counter(str(r[key]) for r in rows))
        out = dict(expected=N, measured_dispatched=self.measured_started, received=len(rows),
                   manifest_unique=len({r["prompt_sha256"] for r in self.manifest}), exact_success=len(good),
                   measured_input_counts=counts("actual_input"), measured_output_counts=counts("actual_output"),
                   done_counts=counts("done"), reported_server_ids=len(server_ids),
                   unique_reported_server_ids=len(set(server_ids)), missing_indices=sorted(set(range(N))-set(indices)),
                   duplicate_indices=[key for key,n in Counter(indices).items() if n>1],
                   failed_indices=sorted(r["index"] for r in rows if r not in good),
                   exact_input_tokens=sum(r["actual_input"] for r in good),
                   exact_output_tokens=sum(r["actual_output"] for r in good),
                   warmup_receipts=sum(r["phase"] == "warmup" for r in self.records))
        warm = [r for r in self.records if r["phase"] == "warmup"]
        warm_ok = (len(warm) == 1 and warm[0]["done"] and warm[0]["http_status"] == 200
                   and warm[0]["actual_input"] == INPUT and warm[0]["actual_output"] == 32
                   and (warm[0]["finish_reason"] or {}).get("type") == "length"
                   and self.manifest and warm[0]["prompt_sha256"] == self.manifest[0]["prompt_sha256"])
        out["passed"] = bool(len(good) == N and set(indices) == set(range(N)) and len(rows) == N
                             and out["manifest_unique"] == N and len(set(server_ids)) == N and warm_ok)
        dump(self.folder / "audit.json", out)
        return out


def instrument(audit):
    if hashlib.sha256(Path(serving.__file__).read_bytes()).hexdigest() != PIN:
        raise RuntimeError(f"The official serving.py must have SHA256 {PIN}. Select the pinned source with PYTHONPATH.")
    original = serving.async_request_sglang_generate
    s = inspect.getsource(original)
    s = one(s, "        generated_text = \"\"", "        receipt = _receipt_audit.start(request_func_input)\n        observed_meta = terminal_meta = None\n        generated_text = \"\"")
    s = one(s, "                if response.status == 200:", "                receipt['http_status'] = response.status\n                if response.status == 200:")
    s = one(s, 'if sse_data == b"[DONE]":\n                            pass',
            'if sse_data == b"[DONE]":\n                            receipt["done"] = True')
    s = one(s, '                            _meta_info = data.get("meta_info") or {}',
            '''                            if data.get("error") is not None:
                                receipt["error_frame"] = True
                            _meta_info = data.get("meta_info") or {}
                            if _meta_info:
                                observed_meta = _meta_info
                                if _meta_info.get("finish_reason") is not None:
                                    terminal_meta = _meta_info''')
    s = one(s, "    return output", "    _receipt_audit.end(receipt, observed_meta, terminal_meta, output)\n    return output")
    # Preserve module globals so cli_main's subsequently assigned args stay live.
    serving.__dict__["_receipt_audit"] = audit
    exec(compile(s, "<pinned official native client with per-stream receipts>", "exec"), serving.__dict__)
    serving.ASYNC_REQUEST_FUNCS["sglang"] = serving.async_request_sglang_generate
    serving.get_dataset = functools.partial(audit.dataset, serving.get_dataset)
    # Keep the official retokenization, timing and calculations. Filter just the file write.
    b = one(inspect.getsource(serving.benchmark),
            'file.write(json.dumps(result_for_dump) + "\\n")',
            'file.write(json.dumps(_retained_result(result_for_dump), allow_nan=False) + "\\n")')
    serving.__dict__["_retained_result"] = retained_result
    exec(compile(b, "<official benchmark with selected result fields>", "exec"), serving.__dict__)


def main():
    folder = Path(os.environ["RAW_AUDIT_DIR"])
    folder.mkdir(parents=True, exist_ok=False)
    audit = Audit(folder)
    instrument(audit)
    try:
        serving.cli_main()
    finally:
        result = audit.finish()
        print("Native receipt audit", json.dumps({k:result[k] for k in ("received","exact_success","passed")}), flush=True)
    if not result["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
