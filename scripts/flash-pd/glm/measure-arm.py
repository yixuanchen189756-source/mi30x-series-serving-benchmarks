"""Wait for the selected GLM engines, validate cold recall, and measure the requested workload."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener


def verify_prefill_overrides(cfg, mounts, role, quick, dense, table_dir):
    prefill_overrides = []
    env = set(cfg["Env"])
    expected = {}
    if role == "prefill" and quick:
        if ("--disable-custom-all-reduce" in cfg["Cmd"] or not {
                "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4",
                "VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=256",
                "VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0"} <= env):
            raise ValueError("P does not have the measured INT4 QuickReduce settings")
        expected["/usr/local/lib/python3.12/dist-packages/vllm/distributed/"
                 "device_communicators/quick_all_reduce.py"] = (
            "9b4512195eaf7084f9d8532ed3c5efc39b43df5cc2c8d30cfda185c91c956b1b")
    elif ("--disable-custom-all-reduce" not in cfg["Cmd"] or
          any(e.startswith("VLLM_ROCM_QUICK_REDUCE_") for e in env)):
        raise ValueError(f"Unexpected collective configuration on {role}")
    if role == "prefill" and dense:
        for pair in ("N=1024-K=4096", "N=4096-K=3072"):
            name_table = f"GEMM-A8W8_BLOCKSCALE-{pair}.json"
            shipped = table_dir / name_table
            dest = "/usr/local/lib/python3.12/dist-packages/aiter/ops/triton/configs/" + (
                f"gfx942/triton/gemm/gemm_a8w8_blockscale/{name_table}")
            expected[dest] = sha256(shipped.read_bytes()).hexdigest()
    actual = {m["Destination"]: m for m in mounts if
              m["Destination"].endswith("/quick_all_reduce.py") or
              "/gfx942/triton/gemm/gemm_a8w8_blockscale/" in m["Destination"]}
    if expected.keys() != actual.keys():
        raise ValueError(f"Unexpected {role} P-tuning mounts: {list(actual)}")
    for dest, digest in expected.items():
        mount = actual[dest]
        if mount["RW"] or sha256(Path(mount["Source"]).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected contents or permissions on {dest}")
        prefill_overrides.append({"destination": dest, "sha256": digest})
    return prefill_overrides


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=("baseline", "chunked", "combined"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu-collector", type=Path)
    ap.add_argument("--n200", action="store_true", help="Measure the paired 200 × 50K/5K at concurrency 64")
    ap.add_argument("--tp8", choices=("ep", "tp"), help="Measure the ordinary single TP8 service on port 32751")
    ap.add_argument("--tp8-container", help="Name of an isolated GLM TP8 startup variant")
    ap.add_argument("--mtp", type=int, help="Verify a stock 0.34 PD deployment with this MTP draft length")
    ap.add_argument("--decode-tuned", action="store_true", help="Use the isolated decode container with tuned FP8 MoE tiles")
    ap.add_argument("--p-quickreduce-int4", action="store_true", help="Verify P-only INT4 QuickReduce")
    ap.add_argument("--p-dense", action="store_true", help="Verify P-only native gfx942 dense GEMM tables")
    args = ap.parse_args()
    if args.mtp is not None and (args.mtp < 1 or args.tp8):
        ap.error("--mtp requires the vLLM 0.34.0 P/D deployment")
    if args.decode_tuned and args.tp8:
        ap.error("--decode-tuned requires the vLLM 0.34.0 P/D deployment")
    if args.tp8 and (args.p_quickreduce_int4 or args.p_dense):
        ap.error("P-side tuning requires the P/D deployment")
    here = Path(__file__).resolve().parent
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("smoke.json", "screen")):
        ap.error("Use a fresh measurement directory")
    suffix = "-v034-ucx-none"
    if args.mtp:
        suffix += f"-mtp{args.mtp}"
    p = f"glm53-flash-vllm-pd-prefill{suffix}-{args.profile}"
    if args.p_quickreduce_int4:
        p += "-qrint4"
    if args.p_dense:
        p += "-dense"
    d = "glm53-flash-vllm-pd-decode" + suffix + ("-dmoe" if args.decode_tuned else "")
    p_port = int(os.environ.get("GLM_P_PORT", 32251))
    d_port = int(os.environ.get("GLM_D_PORT", 32252))
    proxy_port = int(os.environ.get("GLM_PROXY_PORT", 32250))
    workers = {"prefill": (p, p_port), "decode": (d, d_port),
               "proxy": ("glm53-flash-vllm-pd-proxy" + suffix, proxy_port)}
    ports = ["--router-port", str(proxy_port), "--prefill-port", str(p_port), "--decode-port", str(d_port)]
    if args.tp8:
        name = args.tp8_container or "glm53-flash-vllm-tp8-baseline-" + args.tp8
        if not name.startswith("glm53-flash-vllm-tp8-baseline-"):
            ap.error("Expected an isolated GLM TP8 benchmark container")
        workers = {"colocated": (name, 32751)}
        ports = ["--colocated-port", "32751"]
    started = {}
    fetch = build_opener(ProxyHandler({})).open
    status = {"start_unix_s": time.time(), "profile": args.profile,
              "mtp": args.mtp, "decode_tuned": args.decode_tuned,
              "p_quickreduce_int4": args.p_quickreduce_int4, "p_dense": args.p_dense}
    def stage(name):
        status["stage"] = name
        (out / "state.json").write_text(json.dumps(status, indent=2) + "\n")
        print(name, flush=True)
    try:
        stage("waiting")
        for role, (name, _) in workers.items():
            raw = json.loads(subprocess.check_output(["docker", "inspect", name]))[0]
            cfg = raw["Config"]
            mounts = []
            prefill_overrides = []
            if role in ("prefill", "decode") and (args.p_quickreduce_int4 or args.p_dense):
                prefill_overrides = verify_prefill_overrides(
                    cfg, raw["Mounts"], role, args.p_quickreduce_int4, args.p_dense,
                    here.parent / "tables" / "glm-prefill-dense")
            if args.decode_tuned and role == "decode":
                mounts = [mount for mount in raw["Mounts"] if mount["Destination"] == "/opt/glm-d-moe"]
                if (len(mounts) != 1 or mounts[0]["RW"]
                        or "VLLM_TUNED_CONFIG_FOLDER=/opt/glm-d-moe" not in cfg["Env"]):
                    raise ValueError("D is missing the read-only FP8 MoE tuning table")
            if args.mtp and role != "proxy":
                argv = cfg["Cmd"]
                spec = json.loads(argv[argv.index("--speculative-config") + 1])
                if spec != {"method": "mtp", "num_speculative_tokens": args.mtp}:
                    raise ValueError(f"Unexpected speculative configuration on {role}: {spec}")
            started[role] = raw["State"]["StartedAt"]
            (out / f"{role}-config.json").write_text(json.dumps(
                dict(id=raw["Id"], image=raw["Image"], container=name, started=started[role], argv=cfg["Cmd"], decode_tuning_mount=mounts,
                     prefill_overrides=prefill_overrides,
                     env=[e for e in cfg["Env"] if e.startswith(("UCX_", "VLLM_", "AITER_", "FLYDSL_", "NCCL_", "ROCR_"))]),
                indent=2) + "\n")
        ready = set()
        while len(ready) != len(workers):
            for role, (name, port) in workers.items():
                if role in ready:
                    continue
                state = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Status}}", name], text=True).strip()
                if state != "running":
                    raise RuntimeError(f"{name} state={state}")
                try:
                    with fetch(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready.add(role)
                            print(f"{role} ready", flush=True)
                except OSError:
                    pass
            if time.time() - status["start_unix_s"] > 1800:
                raise TimeoutError(f"Not ready: {workers.keys() - ready}")
            if len(ready) != len(workers):
                time.sleep(3)
        for phase in ("smoke", "recall50k"):
            stage(phase)
            lengths = []
            if args.mtp and phase == "smoke":
                # GLM's index_kpool is four. Speculative positions extend the tail ring.
                ring_size = 1 << (args.mtp + 3).bit_length()
                wrap = (2304 // ring_size + 1) * ring_size
                checks = sorted({2305, 2306, 2307, 2308, wrap - 1, wrap, wrap + 1})
                lengths = ["--lengths", *map(str, checks)]
            subprocess.run([sys.executable, str(here / "check-transfer.py"), "--mode", phase,
                            "--version", "0.34.0",
                            "--timeout", "600", *ports, *lengths, "--output", str(out / f"{phase}.json")], check=True)
        stage("screen")
        cmd = [sys.executable, str(here.parent / "sample-screen.py"), "--out", str(out / "runtime.jsonl"),
               "--bench-summary", str(out / "screen/summary.json")]
        if args.gpu_collector:
            cmd += ["--gpu-collector", str(args.gpu_collector)]
        cmd += ports if args.tp8 else ["--prefill-port", str(p_port), "--decode-port", str(d_port)]
        count, parallel, output, timeout = ("200", "64", "5000", "1800") if args.n200 else ("64", "32", "512", "600")
        cmd += ["--", sys.executable, str(here.parent / "bench-pd-screen.py"),
                "--model", "GLM-5.3-Flash", *ports, "--count", count, "--concurrency", parallel,
                "--output-tokens", output, "--timeout", timeout, "--out-dir", str(out / "screen")]
        subprocess.run(cmd, check=True)
        if args.mtp:
            summary = json.loads((out / "runtime.summary.json").read_text())
            spec = summary["decode"].get("spec_decode_between_scrapes", {})
            if not spec.get("observed_drafting") or not 0 < spec["draft_tokens"] <= spec["drafts"] * args.mtp:
                raise ValueError(f"D did not record active MTP drafting within its configured depth: {spec}")
        if args.n200:
            stage("auditing")
            subprocess.run([sys.executable, str(here / "audit-n200.py"), "--topology", "tp8" if args.tp8 else "pd",
                            "--run-dir", str(out)], check=True)
        status["end_unix_s"] = time.time()
        stage("passed")
    except Exception as e:
        status["error"] = str(e)
        stage("failed")
        return 1
    finally:
        for role, (name, _) in workers.items():
            with (out / f"{role}.log").open("wb") as f:
                subprocess.run(["docker", "logs", "--since", started.get(role, str(int(status["start_unix_s"]))), name],
                               stdout=f, stderr=subprocess.STDOUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
