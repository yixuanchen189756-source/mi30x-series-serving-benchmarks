"""Offline check for rendered GLM TP2 plans using the pinned vLLM and proxy CLI parsers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

from vllm.platforms import current_platform
from vllm.entrypoints.cli.serve import ServeSubcommand
from vllm.utils.argparse_utils import FlexibleArgumentParser


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",action="append",type=Path,required=True)
    p.add_argument("--proxy",required=True,type=Path)
    a=p.parse_args()
    # A --network none container without /dev/kfd cannot infer its backend.
    # This is only the default device name needed by the argument factory.
    if not current_platform.device_type:
        current_platform.device_type = "cpu"
    parser=FlexibleArgumentParser()
    ServeSubcommand().subparser_init(parser.add_subparsers())
    proxy_entry=runpy.run_path(str(a.proxy))
    for file in a.plan:
        state=json.loads(file.read_text())
        plans=state["roles"]
        assert set(role["role"] for role in plans)=={"prefill","proxy",*[f"decode{i}" for i in range(state["decode_replicas"])]}
        ports=[]
        smi=[]
        for role in plans:
            argv=role["command"]
            ports.append(role["api_port"])
            mounts=[v for v in argv if ":/opt/glm-tp2-moe/" in v]
            table=role.get("moe_table")
            assert not any("QUICK_REDUCE" in v or "N=512," in v for v in argv)
            if table:
                assert mounts==[f"{table['source']}:{table['destination']}:ro"]
                assert "VLLM_TUNED_CONFIG_FOLDER=/opt/glm-tp2-moe" in argv
                assert table["destination"].endswith(
                    "/E=288,N=1024,device_name=AMD_Instinct_MI300X,dtype=fp8_w8a8,block_shape=[128,128].json"
                )
            else:
                assert not mounts and not any("TUNED_CONFIG_FOLDER=" in v for v in argv)
            if role["role"]=="proxy":
                original=sys.argv
                try:
                    sys.argv=["proxy",*argv[argv.index("/bench/proxy.py")+1:]]
                    proxy=proxy_entry["parse_args"]()
                finally:
                    sys.argv=original
                assert proxy.prefiller_instances==[("127.0.0.1",role["prefill_api"])]
                assert proxy.decoder_instances==[("127.0.0.1",v) for v in role["decode_apis"]]
                assert not proxy.decode_overflow and proxy.overflow_config is None
                continue
            parsed=parser.parse_args(argv[argv.index("serve"):])
            assert parsed.tensor_parallel_size==2
            assert parsed.speculative_config=={"method":"mtp","num_speculative_tokens":5}
            assert parsed.max_model_len==state["max_model_len"] and parsed.max_num_seqs==role["seqs"]
            assert parsed.max_num_batched_tokens==role["token_budget"] and not parsed.language_model_only
            caps=parsed.limit_mm_per_prompt
            video=caps["video"] if isinstance(caps,dict) else getattr(caps,"video")
            assert video==0 or getattr(video,"count",None)==0
            config=parsed.kv_transfer_config
            if not isinstance(config,dict):
                config=vars(config)
            assert config["kv_role"]==role["kv_role"] and config["kv_connector"]=="NixlConnector"
            assert config["kv_connector_extra_config"]["ucx_backend_params"]["ucx_error_handling_mode"]=="none"
            assert "--kv-cache-memory-bytes" not in argv and "--kv-offloading-size" not in argv
            assert role["rocr_devices"]==list(map(int,argv[argv.index("--device-ids")+1].split(",")))
            assert "ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in argv
            smi.extend(role["smi_devices"])
            ports.append(role["side_port"])
        assert all(v==1 for v in Counter(smi).values()) and len(smi)==2*(1+state["decode_replicas"])
        assert len(set(ports))==len(ports)
        print(f"{file.name}: {len(smi)} GPU ordinals, {len(ports)} unique ports, all native CLI checks passed")


if __name__=="__main__":
    main()
