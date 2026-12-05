#!/usr/bin/env python3
"""Plan or launch one TP2 prefill engine and up to three independent TP2 decoders."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

IMAGE = "sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7"
MOE_TABLE = "E=288,N=1024,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json"
ROLES = ("prefill", "decode0", "decode1", "decode2")
GROUPS = dict(zip(ROLES, ((0, 1), (2, 3), (4, 5), (6, 7))))
PROXY = Path(__file__).resolve().parents[3] / "vllm-gfx942" / "disagg_proxy_multiturn_sse_lf.py"
DIRECT = build_opener(ProxyHandler({}))


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def kfd_order():
    nodes = []
    for path in sorted(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*"), key=lambda p:int(p.name)):
        if int((path / "gpu_id").read_text()):
            props = dict(s.split(" ", 1) for s in (path / "properties").read_text().splitlines() if " " in s)
            nodes.append((int(props["domain"]), int(props["location_id"])))
    if len(nodes) != 8 or len(set(nodes)) != 8:
        raise ValueError("Expected eight unique KFD GPU nodes for this MI300X prototype")
    return [nodes.index(n) for n in sorted(nodes)]


def validated_table(directory):
    if directory is None:
        return None
    directory=directory.expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f"Expected a tuning directory: {directory}")
    path=directory/MOE_TABLE
    raw=path.read_bytes()
    entries=json.loads(raw)
    required={"BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K","num_warps","num_stages"}
    if not isinstance(entries,dict) or not entries:
        raise ValueError(f"Empty TP2 MoE table: {path}")
    for key,config in entries.items():
        if not key.isdecimal() or int(key)<1 or not isinstance(config,dict) or not required.issubset(config):
            raise ValueError(f"Invalid MoE table entry {key!r} in {path}")
        if any(type(config[field]) is not int or config[field]<=0 for field in required):
            raise ValueError(f"Invalid positive kernel parameters in {path}, M={key}")
    return {"source":str(path),"destination":"/opt/glm-tp2-moe/"+MOE_TABLE,
            "sha256":hashlib.sha256(raw).hexdigest(),"rows":len(entries)}


def build(a, role, mapping):
    is_proxy = role == "proxy"
    is_p = role == "prefill"
    names = "-proxy-" + str(a.decoders) + "d" if is_proxy else "-" + role
    name = "glm53-flash-p2d6" + names
    api = a.port_base + (0 if a.decoders == 3 else 5) if is_proxy else a.port_base + 1 + ROLES.index(role)
    args = ["docker", "run", "-d", "--pull", "never", "--network", "host", "--name", name,
            "--log-driver", "local", "--log-opt", "max-size=100m", "--log-opt", "max-file=3"]
    if is_proxy:
        p_api = a.port_base + 1
        d_apis = list(range(a.port_base+2, a.port_base+2+a.decoders))
        args += ["-v",f"{PROXY}:/bench/proxy.py:ro","--entrypoint","python3",IMAGE,
                 "-u","/bench/proxy.py","--host","127.0.0.1","--port",str(api),
                 "--prefiller-host","127.0.0.1","--prefiller-port",str(p_api),
                 "--decoder-host",*(["127.0.0.1"]*a.decoders),"--decoder-port",*map(str,d_apis)]
        return {"role":role,"name":name,"api_port":api,"prefill_api":p_api,"decode_apis":d_apis,
                "decode_routing":"round-robin","prefill_local_generation":False,
                "proxy_sha256":hashlib.sha256(PROXY.read_bytes()).hexdigest(),"command":args}
    group = GROUPS[role]
    if a.gpu_numbering == "smi":
        smi, hip = list(group), [mapping[g] for g in group]
    else:
        hip, smi = list(group), [mapping.index(g) for g in group]
    side = a.side_base + 10*ROLES.index(role)
    num_seqs = a.p_seqs if is_p else a.d_seqs
    tokens = a.p_batch if is_p else a.d_batch
    frac = a.p_fraction if is_p else a.d_fraction
    kv = {"kv_connector":"NixlConnector","kv_role":"kv_producer" if is_p else "kv_consumer",
          "kv_buffer_device":"cuda","kv_load_failure_policy":"fail","kv_connector_extra_config":{
          "backends":["UCX"],"ucx_backend_params":{"ucx_error_handling_mode":"none"}}}
    role_cache = a.cache_root / name
    env = dict(ROCR_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",VLLM_SSM_CONV_STATE_LAYOUT="DS",
        VLLM_ROCM_USE_AITER="1",VLLM_ROCM_USE_AITER_MOE="0",VLLM_DISABLE_SHARED_EXPERTS_STREAM="1",
        VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS="0",VLLM_USE_RUST_FRONTEND="0",
        VLLM_NO_USAGE_STATS="1",VLLM_ENGINE_READY_TIMEOUT_S="3600",VLLM_HOST_IP="127.0.0.1",
        HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HSA_ENABLE_IPC_MODE_LEGACY="0",
        HSA_NO_SCRATCH_RECLAIM="1",NCCL_CUMEM_ENABLE="0",NCCL_IB_DISABLE="1",NCCL_SOCKET_IFNAME="lo",
        OMP_NUM_THREADS="4",MAX_JOBS="8",TRITON_CACHE_DIR="/root/.cache/triton",
        TILELANG_CACHE_DIR="/root/.cache/tilelang",AITER_ROCM_ARCH="gfx942",PYTORCH_ROCM_ARCH="gfx942",
        UCX_TLS="self,sm,tcp,rocm_copy,rocm_ipc",UCX_RCACHE_MAX_UNRELEASED="1024",UCX_PROTO_INFO="y",
        VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",VLLM_NIXL_SIDE_CHANNEL_PORT=str(side))
    if is_p:
        env["FLYDSL_FP8_MQA_LOGITS_VARIANT"] = "mfma_r4_w4"
    args += ["--entrypoint","vllm","--ipc","host","--pid","host","--device","/dev/kfd","--device","/dev/dri",
             "--group-add","video","--security-opt","seccomp=unconfined","--ulimit","memlock=-1",
             "--ulimit","stack=67108864","--label","mi300x.flash-pd.gpus="+",".join(map(str,smi)),
             "-v",f"{a.model_dir}:/model:ro","-v",f"{role_cache}:/root/.cache:rw"]
    table=validated_table(a.p_moe_table_dir if is_p else a.d_moe_table_dir)
    if table:
        args += ["-v",f"{table['source']}:{table['destination']}:ro"]
        env["VLLM_TUNED_CONFIG_FOLDER"]="/opt/glm-tp2-moe"
    for key,value in env.items():
        args += ["-e",key+"="+value]
    args += [IMAGE,"serve","/model","--served-model-name","GLM-5.3-Flash","--host","127.0.0.1",
             "--port",str(api),"--device-ids",",".join(map(str,hip)),"--tensor-parallel-size","2",
             "--distributed-executor-backend","mp","--no-async-scheduling","--enable-prefix-caching",
             "--disable-custom-all-reduce","--moe-backend","triton","--max-model-len",str(a.context),
             "--max-num-seqs",str(num_seqs),"--max-num-batched-tokens",str(tokens),
             "--speculative-config",'{"method":"mtp","num_speculative_tokens":5}',
             "--gpu-memory-utilization",str(frac),"--compilation-config",'{"custom_ops":["+silu_and_mul","+silu_and_mul_with_clamp"]}',
             "--tool-call-parser","glm47","--reasoning-parser","glm47","--enable-auto-tool-choice",
             "--enable-prompt-tokens-details","--limit-mm-per-prompt",'{"video":0}',
             "--kv-transfer-config",json.dumps(kv,separators=(",",":"))]
    if is_p:
        args += ["--long-prefill-token-threshold",str(a.p_threshold)]
    return {"role":role,"name":name,"smi_devices":smi,"rocr_devices":hip,"api_port":api,"side_port":side,
            "cache_dir":str(role_cache),"model_dir":str(a.model_dir),"seqs":num_seqs,"token_budget":tokens,
            "gpu_fraction":frac,"kv_role":kv["kv_role"],"moe_table":table,"command":args}


def check_ports(ports):
    for port in ports:
        with socket.socket() as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1",port)) == 0:
                raise ValueError(f"Loopback TCP {port} already has a listener")


def start_worker_or_proxy(a, item):
    name=item["name"]
    command=item["command"]
    signature=hashlib.sha256(json.dumps([command,item.get("proxy_sha256"),item.get("moe_table")],separators=(",",":")).encode()).hexdigest()
    status=run("docker","ps","-a","--filter",f"name=^/{name}$","--format","{{.State}}")
    if status:
        old=run("docker","inspect","-f",'{{index .Config.Labels "mi300x.p2d6.signature"}}',name)
        if old!=signature:
            raise ValueError(f"Existing {name} has a different configuration. Preserve or retire it before reusing this name.")
        if status=="running":
            print(f"{name} already running",flush=True)
            return
        if status not in ("created","exited"):
            raise ValueError(f"{name} is {status}")
    if item["role"]=="proxy":
        check_ports([item["api_port"]])
        check_endpoints([item["prefill_api"],*item["decode_apis"]],a.health_timeout)
    else:
        check_ports([item["api_port"],item["side_port"]])
        if not all((a.model_dir / s).is_file() for s in ("config.json","model.safetensors.index.json")):
            raise ValueError(f"GLM checkpoint absent at {a.model_dir}")
        cards=json.loads(run("rocm-smi","--showmeminfo","vram","--json"))
        for gpu in item["smi_devices"]:
            used=int(cards[f"card{gpu}"]["VRAM Total Used Memory (B)"])
            if used>1<<30:
                raise ValueError(f"SMI GPU {gpu} uses {used/2**30:.2f} GiB")
        live=run("docker","ps","--filter","label=mi300x.flash-pd.gpus",
                 "--format",'{{.Names}} {{.Label "mi300x.flash-pd.gpus"}}')
        for line in live.splitlines():
            other,ids=line.split()
            if set(item["smi_devices"]) & {int(v) for v in ids.split(",")}:
                raise ValueError(f"GPU allocation overlaps live container {other}")
        Path(item["cache_dir"]).mkdir(parents=True,exist_ok=True)
    if status:
        subprocess.run(["docker","start",name],check=True)
    else:
        subprocess.run([*command[:2],"--label","mi300x.p2d6.signature="+signature,*command[2:]],check=True)


def check_endpoints(endpoints,timeout):
    until=time.monotonic()+timeout
    pending=set(endpoints)
    while pending:
        for port in sorted(pending):
            try:
                with DIRECT.open(f"http://127.0.0.1:{port}/health",timeout=2) as response:
                    if response.status==200:
                        pending.remove(port)
            except (OSError,URLError):
                pass
        if pending and time.monotonic()>=until:
            raise ValueError("Workers failed health readiness by timeout: "+str(sorted(pending)))
        if pending:
            time.sleep(2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=(*ROLES,"proxy","all"),nargs="?",default="all")
    switch=p.add_mutually_exclusive_group()
    switch.add_argument("--start",action="store_true",help="Start selected containers; the default is a plan only")
    switch.add_argument("--dry-run",action="store_true",help="Print the plan without Docker or service operations (default)")
    p.add_argument("--decoders",type=int,choices=(1,3),default=3)
    p.add_argument("--gpu-numbering",choices=("smi","rocr"),default="smi")
    p.add_argument("--model-dir",type=Path,default=os.environ.get("GLM_MODEL_DIR","/data/nvme0/weights/GLM-5.3-Flash"))
    p.add_argument("--cache-root",type=Path,default=os.environ.get("GLM_CACHE_ROOT",str(Path.home()/".cache/glm-flash-p2d6")))
    p.add_argument("--p-moe-table-dir",type=Path,help="Prefill-only measured MI300X E288 I1024 TP2 MoE table directory")
    p.add_argument("--d-moe-table-dir",type=Path,help="Decode-only measured MI300X E288 I1024 TP2 table, shared by the D replicas")
    p.add_argument("--port-base",type=int,default=32450)
    p.add_argument("--side-base",type=int,default=32551)
    p.add_argument("--context",type=int,default=294912)
    p.add_argument("--p-seqs",type=int,default=96)
    p.add_argument("--d-seqs",type=int,default=32,help="Scheduler slots per independent D replica")
    p.add_argument("--p-batch",type=int,default=24576)
    p.add_argument("--d-batch",type=int,default=8192)
    p.add_argument("--p-threshold",type=int,default=8192)
    p.add_argument("--p-fraction",type=float,default=.975)
    p.add_argument("--d-fraction",type=float,default=.975)
    p.add_argument("--health-timeout",type=int,default=1800)
    p.add_argument("--shell",action="store_true",help="Print the generated Docker argv in shell notation")
    a=p.parse_args()
    all_ports=[*(a.port_base+i for i in range(6)),*(a.side_base+10*i for i in range(4))]
    if len(set(all_ports))!=len(all_ports) or not all(1024<=v<=65535 for v in all_ports):
        p.error("API and NIXL side channel ports must be distinct unprivileged TCP ports")
    if min(a.context,a.p_seqs,a.d_seqs,a.p_batch,a.d_batch,a.p_threshold,a.health_timeout)<=0 or not (
            a.p_seqs<=a.p_batch and a.d_seqs<=a.d_batch and a.p_threshold<=a.p_batch and
            0<a.p_fraction<1 and 0<a.d_fraction<1):
        p.error("Invalid scheduler limits, GPU fractions or health timeout")
    if a.decoders==1 and a.role in ("decode1","decode2"):
        p.error("The one-decoder preflight uses decode0")
    a.model_dir=a.model_dir.expanduser().resolve()
    a.cache_root=a.cache_root.expanduser().resolve()
    mapping=kfd_order()
    active=[*ROLES[:1+a.decoders],"proxy"] if a.role=="all" else [a.role]
    items=[build(a,role,mapping) for role in active]
    if not a.start:
        if a.shell:
            for item in items:
                print(shlex.join(item["command"]))
        else:
            print(json.dumps({"image":IMAGE,"gpu_numbering":a.gpu_numbering,"smi_to_rocr":mapping,
                              "max_model_len":a.context,"decode_replicas":a.decoders,"roles":items},indent=2))
        return
    if run("docker","image","inspect","--format","{{.Id}}",IMAGE)!=IMAGE:
        raise ValueError("Local image does not match pinned ROCm vLLM")
    a.cache_root.mkdir(parents=True,exist_ok=True)
    with (a.cache_root/".launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for item in items:
            start_worker_or_proxy(a,item)


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
