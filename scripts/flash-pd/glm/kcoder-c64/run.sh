#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
plan_only=false
if [[ ${1:-} == --plan ]]; then
    plan_only=true
    shift
fi
if (( $# != 5 )) || [[ ! $1 =~ ^(pure|overflow|overflow-cpu)$ ]]; then
    echo "Usage: $0 [--plan] {pure|overflow|overflow-cpu} RESEARCH_RUNNER TASK_PACKAGE KCODER_BINARY OUT" >&2
    exit 2
fi
arm=$1
runner=$(realpath -e -- "$2")
package=$(realpath -e -- "$3")
binary=$(realpath -e -- "$4")
out=$(realpath -m -- "$5")
client=$here/client.json
if [[ ! -r $runner || ! -x $binary || -e $out ]]; then
    echo "Use an existing research runner and KCoder binary with a fresh output path." >&2
    exit 2
fi

binary_sha=$(sha256sum < "$binary")
binary_sha=${binary_sha%% *}
expected_binary_sha=$(jq -er --arg arm "$arm" '.arms[$arm].binary_sha256' "$client")
if [[ $binary_sha != "$expected_binary_sha" ]]; then
    echo "Use the KCoder build recorded for $arm in $client." >&2
    exit 2
fi

port=${GLM_PROXY_PORT:-32250}
p_port=${GLM_P_PORT:-32251}
d_port=${GLM_D_PORT:-32252}
if ! proxy=$(curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/health"); then
    exit 1
fi
if ! jq -e --arg arm "$arm" --slurpfile expected "$here/policy/config.json" '
    .status == "ok" and
    (if $arm == "pure" then .decode_overflow == null
     else .decode_overflow.policy == $expected[0] and .decode_overflow.policy_error == null end)
' <<<"$proxy" >/dev/null; then
    echo "The proxy policy does not match the $arm run configuration." >&2
    exit 1
fi

args=(--package "$package" --out "$out" --port "$port" --prefill-port "$p_port" --decode-ports "$d_port"
    --meter-port "$(jq -er '.meter_port' "$client")" --timeout "$(jq -er '.request_timeout_s' "$client")"
    --output-limit "$(jq -er '.local_output_limit' "$client")"
    --wire-output-limit "$(jq -er '.wire_output_limit' "$client")"
    --vision --kcoder-binary "$binary")
if jq -e --arg arm "$arm" '.arms[$arm].pd_route_affinity' "$client" >/dev/null; then
    args+=(--pd-route-affinity)
fi
if ! jq -e --arg arm "$arm" '.arms[$arm].cpu_kv_offload' "$client" >/dev/null; then
    args+=(--no-cpu-offload)
fi
plan=$(python3 -B "$runner" "${args[@]}" --plan)
if ! jq -e --arg arm "$arm" --slurpfile profile "$client" '
    $profile[0] as $p | $p.arms[$arm] as $a |
    .manifest_sha256 == $p.manifest_sha256 and .model == $p.model and
    .users == $p.users and .concurrency == $p.concurrency and .planned_rounds == $p.planned_rounds and
    .context_limit == $p.context_limit and .output_limit == $p.local_output_limit and
    .wire_output_limit == $p.wire_output_limit and .vision == $p.vision and
    (.pd_route_affinity // false) == $a.pd_route_affinity and
    all(.roles.prefill, .roles.decode;
        .gpu_memory_utilization == "0.975" and .cpu_kv_offload == $a.cpu_kv_offload and
        (if $a.cpu_kv_offload then (.cpu_kv_metrics | contains("lazy_offload=\"true\"")) else true end))
' <<<"$plan" >/dev/null; then
    echo "The research runner's plan does not match the recorded $arm configuration." >&2
    exit 1
fi
if $plan_only; then
    printf '%s\n' "$plan"
    exit 0
fi
exec python3 -B "$runner" "${args[@]}"
