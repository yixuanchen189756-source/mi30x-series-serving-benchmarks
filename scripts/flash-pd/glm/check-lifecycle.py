"""Exercise launch, reuse and conflict branches with mock Docker, VRAM and sockets."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
base = "sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7"
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors.index.json").write_text("{}")
    aiter = root / "cache" / "aiter-4ddadc9b1b7b"
    aiter.mkdir(parents=True)
    (aiter / "module_aiter_core.so").write_bytes(b"mock")
    def fake(name, source):
        path = root / name
        path.write_text("#!/usr/bin/env python3\n" + source)
        path.chmod(0o755)
    fake("docker", '''import os, sys, json
a=sys.argv[1:]; f=os.environ["MOCK_LOG"]
with open(f,"a") as g: g.write(json.dumps(a)+"\\n")
if a[:2]==["image","inspect"]:
    print("1 "+os.environ["BASE"] if ".Config.Labels" in " ".join(a) else os.environ["BASE"])
elif a[0]=="ps" and "-a" in a: print(os.environ.get("TEST_STATE",""))
elif a[0]=="inspect": print(os.environ.get("TEST_SIG",""))
''')
    fake("ss", 'import os; print(os.environ.get("TEST_SOCKET",""))')
    fake("rocm-smi", '''import os,json
print(json.dumps({f"card{i}":{"VRAM Total Used Memory (B)":int(os.environ.get("TEST_BUSY","0"))} for i in range(8)}))
''')
    env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", MOCK_LOG=str(root / "log"),
               GLM_MODEL_DIR=str(model), GLM_CACHE_ROOT=str(root / "cache"), BASE=base)
    def invoke(role, profile, code=0, *, mtp=None, **options):
        (root / "log").write_text("")
        flags = ["--mtp", str(mtp)] if mtp is not None else []
        outcome = subprocess.run(["bash", str(here / "launch.sh"), *flags, role, profile], env=env | options, capture_output=True, text=True)
        assert outcome.returncode == code, (outcome.stdout, outcome.stderr, options)
        return [json.loads(line) for line in (root / "log").read_text().splitlines()]
    for role, profile in (("prefill","baseline"),("prefill","combined"),("decode","baseline"),("proxy","baseline")):
        options = dict(GLM_PD_VLLM="0.34.0", GLM_PD_UCX_ERROR_MODE="none")
        calls = invoke(role,profile,**options)
        [run] = [a for a in calls if a[0] == "run"]
        signature = next(v.split("=",1)[1] for v in run if v.startswith("mi300x.glm-pd.signature="))
        reused = invoke(role,profile,TEST_STATE="running",TEST_SIG=signature,**options)
        assert not any(a[0] in ("run","start") for a in reused)
        started = invoke(role,profile,TEST_STATE="exited",TEST_SIG=signature,**options)
        assert any(a[0] == "start" for a in started)
        refused = invoke(role,profile,1,TEST_STATE="running",TEST_SIG="other",**options)
        port = {"prefill":32251,"decode":32252,"proxy":32250}[role]
        refused += invoke(role,profile,1,TEST_SOCKET=f"LISTEN 0 1024 127.0.0.1:{port} 0.0.0.0:*",**options)
        if role != "proxy":
            refused += invoke(role,profile,1,TEST_BUSY=str(2 << 30),**options)
        assert not any(a[0] in ("run","start") for a in refused)
    for role in ("prefill", "decode", "proxy"):
        options = dict(GLM_PD_VLLM="0.34.0", GLM_PD_UCX_ERROR_MODE="none")
        [run] = [a for a in invoke(role, "combined", mtp=5, **options) if a[0] == "run"]
        assert "-mtp5" in run[run.index("--name") + 1]
        if role != "proxy":
            spec = json.loads(run[run.index("--speculative-config") + 1])
            assert spec == {"method": "mtp", "num_speculative_tokens": 5}
        signature = next(v.split("=", 1)[1] for v in run if v.startswith("mi300x.glm-pd.signature="))
        assert not any(a[0] in ("run", "start") for a in invoke(
            role, "combined", mtp=5, TEST_STATE="running", TEST_SIG=signature, **options))
    assert not invoke("decode", "combined", 2, mtp=5, GLM_PD_VLLM="amd")
    assert not invoke("decode", "combined", 2, mtp=0)
    tune = root / "decode-tune"
    tune.mkdir()
    table = tune / "E=288,N=512,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json"
    table.write_text('{"64":{}}')
    options = dict(GLM_PD_VLLM="0.34.0", GLM_PD_D_MOE_CONFIG_DIR=str(tune))
    [run] = [a for a in invoke("decode", "combined", mtp=5, **options) if a[0] == "run"]
    assert run[run.index("--name") + 1].endswith("-mtp5-dmoe")
    assert f"{tune}:/opt/glm-d-moe:ro" in run
    signature = next(v.split("=", 1)[1] for v in run if v.startswith("mi300x.glm-pd.signature="))
    [run] = [a for a in invoke("prefill", "combined", mtp=5, **options) if a[0] == "run"]
    assert f"{tune}:/opt/glm-d-moe:ro" not in run
    table.write_text('{"128":{}}')
    calls = invoke("decode", "combined", 1, mtp=5, TEST_STATE="exited", TEST_SIG=signature, **options)
    assert not any(a[0] in ("run", "start") for a in calls)
    print("Passed fresh, running, stopped, stale signature, occupied port, occupied GPU and MTP isolation cases.")
