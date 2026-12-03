#!/usr/bin/env python3
"""Export aggregate statistics and a Chinese report from completed native C64 runs."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile

import compare


MODEL = "DeepSeek-V4.1-Flash-1017"
MODES = {"tp8": "tp8_fp8", "pd": "pd_fp8"}
STAT_FIELDS = ("n", "min", "mean", "p50", "p95", "max")
ROLE_FIELDS = ("tp_size", "ep_size", "attn_cp_size", "attn_dp_size", "page_size", "chunked_prefill_size",
               "context_length", "max_running_requests", "cuda_graph_max_bs_decode", "mem_fraction_static",
               "swa_full_tokens_ratio", "speculative_dspark_block_size")
OFFICIAL_FIELDS = ("duration", "completed", "total_input_tokens", "total_output_tokens", "input_throughput",
                   "output_throughput", "total_throughput", "request_throughput", "max_output_tokens_per_s")


def numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Missing or non-numeric aggregate")
    return value


def numbers(source, fields):
    return {key: numeric(source[key]) for key in fields}


def aggregate_window(win):
    if win is None:
        return None
    out = numbers(win, ("interval_s", "snapshots"))
    for key in ("decode_scheduler_output_tok_s", "prefill_scheduler_uncached_tok_s"):
        out[key] = None if win[key] is None else numeric(win[key])
    for key in ("running_requests", "waiting_P", "waiting_D", "waiting_shared", "GFX_busy_P_pct",
                "GFX_busy_D_pct", "GFX_busy_shared_pct"):
        if win.get(key) is not None:
            out[key] = numbers(win[key], STAT_FIELDS)
    return out


def role_config(directory, mode):
    requested = compare.load(directory/"requested-config.json")
    roles = {}
    for role, (filename, _) in compare.MODES[mode]["roles"].items():
        info = compare.load(compare.role_snapshot(directory, role, filename))
        args = requested.get(role, requested)
        env = args.get("flags") or args["env"]
        compare.require(info["served_model_name"] == MODEL and info["speculative_algorithm"] == "DSPARK"
                        and info["speculative_dspark_block_size"] == 5 and info["context_length"] == 67584
                        and info["kv_cache_dtype"] == "fp8_e4m3", "Model, context, KV or DSPARK mismatch")
        compare.require(str(env["SGLANG_DSV41_TORCH_PREFILL_INDEXER"]) == "0"
                        and str(env.get("SGLANG_OPT_DSV41_DECODE_INDEXER_FP8", "0")) == "0"
                        and str(env["SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE"]) == "1",
                        "Unexpected prefill, decode or verify indexer profile")
        settings = numbers(info, ROLE_FIELDS)
        settings["kv_cache_dtype"] = "fp8_e4m3"
        states = info["internal_states"]
        settings["token_capacity_by_scheduler"] = [numeric(x["memory_usage"]["token_capacity"]) for x in states]
        settings["swa_capacity_by_scheduler"] = [numeric(x["memory_usage"]["token_capacity_swa"]) for x in states]
        settings["running_limit_by_scheduler"] = [numeric(x["effective_max_running_requests_per_dp"]) for x in states]
        roles[role] = settings
    return roles


def phases(rows, directory, mode):
    start = min(x["started_unix_s"] for x in rows)
    split = max(x["started_unix_s"] + x["ttft_s"] for x in rows)
    end = max(x["finished_unix_s"] for x in rows)
    samples = compare.telemetry(directory, start, end, mode)
    result = {}
    for name, lo, hi in (("until_last_first_token", start, split), ("drain", split, end)):
        chosen = [s for s in samples if lo <= s["t"] <= hi]
        result[name] = {"duration_s": hi-lo, "finished": sum(lo < x["finished_unix_s"] <= hi for x in rows),
                        "telemetry": aggregate_window(compare.window(chosen)) if len(chosen) >= 2 else None}
    result["median_sample_interval_s"] = median(b["t"]-a["t"] for a, b in zip(samples, samples[1:]))
    return result


def extract(directory, key):
    mode = MODES[key]
    # The local audit helper validates every receipt, the official token totals, cache
    # and service topology. Only explicitly selected scalar aggregates are exported.
    run, hashes, cached = compare.read_arm(directory, mode)
    manifest = compare.load(directory/"receipts/manifest.json")
    receipt_rows = compare.lines(directory/"receipts/receipts.jsonl")
    measured = [x for x in receipt_rows if x["phase"] == "measured"]
    warm = next(x for x in receipt_rows if x["phase"] == "warmup")
    compare.require(warm["prompt_sha256"] == hashes[0] and warm["actual_output"] == 32,
                    "Warmup was not the first measured prompt with 32 output tokens")
    cli = manifest["python_args"]
    compare.require("--tokenize-prompt" in cli and "--cache-report" in cli and "--output-details" in cli,
                    "Official client command lacks required workload flags")
    official, = compare.lines(directory/"bench_result_50k_5k_c64.jsonl")
    aggregate = numbers(official, OFFICIAL_FIELDS)
    latency = {metric: {p: numeric(official[f"{p}_{metric}_ms"]) for p in ("mean", "median", "p95", "p99")}
               for metric in ("ttft", "tpot", "e2e_latency")}
    sched = run["scheduler_running"]
    scheduler = {"observed_running_peak": numeric(sched["simultaneous_peak"]),
                 "ranks_at_simultaneous_peak": [numeric(x) for x in sched["at_peak_by_rank"]],
                 "windows": {k: aggregate_window(run["scheduler_windows"][k])
                             for k in ("full", "peak_3s", "peak_30s", "peak_60s")}}
    middle = run["completion20_to_180"]
    scheduler["completion20_to_180"] = {"duration_s": numeric(middle["elapsed_s"]),
                                        "telemetry": aggregate_window(middle["scheduler"])}
    tail = run["acceptance"]["last_finisher"]
    accept = {bucket: numbers(run["acceptance"][bucket], ("requests", "reporting", "output_tokens_per_verify_step"))
              for bucket in ("all", "last_20_finishers", "last_10_finishers")}
    accept["last_finisher"] = numbers(tail, ("spec_accept_length", "spec_verify_ct", "seconds_as_only_unfinished_request"))
    config = role_config(directory, mode)
    result = {"schema_version": 1, "arm": key, "model": MODEL,
              "workload": {"seed": 42, "requests": len(measured), "unique_inputs": len(set(hashes)),
                           "input_tokens_each": 50000, "output_tokens_each": 5000, "client_concurrency_limit": 64},
              "precision_profile": {"routed_experts": "load_time_block_fp8_triton",
                                    "prefill_indexer_score": "fp8_eligible_scaled_mm",
                                    "decode_indexer_score": "bf16", "verify_indexer_reuses_bf16_k": True},
              "roles": config, "official": aggregate, "latency_ms": latency,
              "terminal": {"http_200_done_exact_lengths": len(measured), "length_finishes": len(measured),
                           "unique_server_requests": len({x["server_request_id"] for x in measured})},
              "cache": {"warmup_prompt_is_first_measured": True, "warmup_cached_tokens": numeric(warm["cached_tokens"]),
                        "measured_requests_with_hits": sum(c > 0 for c in cached),
                        "first_measured_cached_tokens": numeric(cached[0]), "measured_cached_tokens": sum(cached),
                        "prompt_weighted_hit_pct": 100*sum(cached)/aggregate["total_input_tokens"]},
              "client_inflight": numbers(run["client_inflight"], ("peak", "mean_over_official_batch")),
              "client_after_first_token": numbers(run["client_after_first_ttft"], ("peak", "mean_over_official_batch")),
              "scheduler": scheduler, "phases": phases(measured, directory, mode), "speculation": accept}
    return result, (hashes, manifest["official_module_sha256"], cached)


def compare_arms(arms, private):
    ha, module_a, ca = private["tp8"]
    hb, module_b, cb = private["pd"]
    compare.require(ha == hb and module_a == module_b, "Ordered inputs or official client differ between arms")
    a, b = arms["tp8"], arms["pd"]
    metrics = {"output_tok_s": ("official", "output_throughput"), "duration_s": ("official", "duration"),
               "ttft_mean_ms": ("latency_ms", "ttft", "mean"), "ttft_p99_ms": ("latency_ms", "ttft", "p99"),
               "tpot_mean_ms": ("latency_ms", "tpot", "mean"), "tpot_p99_ms": ("latency_ms", "tpot", "p99"),
               "e2e_p99_ms": ("latency_ms", "e2e_latency", "p99")}
    deltas = {}
    for metric, keys in metrics.items():
        left, right = a, b
        for key in keys:
            left, right = left[key], right[key]
        deltas[metric] = 100*(right/left-1)
    return {"schema_version": 1, "baseline": "tp8", "treatment": "pd",
            "same_200_ordered_inputs": True, "same_official_client": True, "same_warmup_prompt": True,
            "same_per_request_cached_counts": ca == cb, "requests_with_different_cached_counts": sum(x != y for x,y in zip(ca,cb)),
            "pd_relative_to_tp8_pct": deltas}


def table(header, rows):
    return "\n".join("| " + " | ".join(str(cell) for cell in row) + " |"
                     for row in [header, ["---"]*len(header), *rows])


def fmt(value, digits=2):
    return "无有效采样" if value is None else f"{value:,.{digits}f}"


def report(arms, comp):
    a,b = pair = [arms[k] for k in ("tp8","pd")]
    def row(title, getter, digits=2):
        return [title, *(fmt(getter(x), digits) for x in pair)]
    header = ["指标", "TP8 共置", "4P4D 分离"]
    results = [row("完整输出，请求数", lambda x:x["terminal"]["http_200_done_exact_lengths"], 0),
               row("整批耗时（秒）", lambda x:x["official"]["duration"]),
               row("整批输出（token/s）", lambda x:x["official"]["output_throughput"]),
               row("整批输入（token/s）", lambda x:x["official"]["input_throughput"]),
               row("整批输入＋输出（token/s）", lambda x:x["official"]["total_throughput"]),
               row("整批服务速率（请求/s）", lambda x:x["official"]["request_throughput"], 3)]
    for metric,label,divisor in (("ttft","首 token 延迟 TTFT（秒）",1000),("tpot","首 token 后平均每 token 耗时 TPOT（毫秒）",1),
                                 ("e2e_latency","单请求端到端耗时（秒）",1000)):
        results.append([label + "，均值 / 中位 / P95 / P99",
                        *[" / ".join(fmt(x["latency_ms"][metric][k]/divisor) for k in ("mean","median","p95","p99")) for x in pair]])
    peaks = [row("官方客户端 1 秒输出峰值（token/s）", lambda x:x["official"]["max_output_tokens_per_s"],0)]
    for duration in (3, 30, 60):
        def rate(x):
            w = x["scheduler"]["windows"][f"peak_{duration}s"]
            return w["decode_scheduler_output_tok_s"] if w else None
        peaks.append(row(f"调度器约 {duration} 秒窗口最高输出（token/s）", rate))
    peaks.extend([row("客户端同时在途请求峰值", lambda x:x["client_inflight"]["peak"],0),
                  row("已收到首 token 且尚未完成的请求峰值", lambda x:x["client_after_first_token"]["peak"],0),
                  row("调度器同时运行的请求峰值¹", lambda x:x["scheduler"]["observed_running_peak"],0)])
    cache = [row("正式请求有缓存命中的数量", lambda x:x["cache"]["measured_requests_with_hits"],0),
             row("正式请求命中的输入 token", lambda x:x["cache"]["measured_cached_tokens"],0),
             row("正式输入按 token 加权命中率（%）", lambda x:x["cache"]["prompt_weighted_hit_pct"],4),
             row("首个正式请求命中的 token", lambda x:x["cache"]["first_measured_cached_tokens"],0)]
    configs = []
    for name,role,arm in (("TP8 共置","colocate",a),("4P4D 预填充","prefill",b),("4P4D 解码","decode",b)):
        cfg = arm["roles"][role]
        def grouping(field):
            counts = cfg[field]
            return f"{counts[0]:,} × {len(counts)}" if len(set(counts)) == 1 else ", ".join(map(str,counts))
        configs.append([name, f"{cfg['tp_size']} / {cfg['attn_cp_size']} / {cfg['attn_dp_size']}",
                        fmt(cfg["mem_fraction_static"]), grouping("token_capacity_by_scheduler"), grouping("swa_capacity_by_scheduler"),
                        grouping("running_limit_by_scheduler"),fmt(cfg["chunked_prefill_size"],0)])
    stages = []
    for name, arm in (("TP8",a),("4P4D",b)):
        for stage,label in (("until_last_first_token","派发至全部收到首 token"),("drain","余下的解码收尾")):
            p = arm["phases"][stage]
            w = p["telemetry"] or {}
            def gauge(key):
                return fmt(w.get(key,{}).get("mean"),1)
            gfx = (gauge("GFX_busy_P_pct")+" / "+gauge("GFX_busy_D_pct")) if name=="4P4D" else gauge("GFX_busy_shared_pct")
            queue = (gauge("waiting_P")+" / "+gauge("waiting_D")) if name=="4P4D" else gauge("waiting_shared")
            stages.append([name,label,fmt(p["duration_s"]),p["finished"],fmt(w.get("prefill_scheduler_uncached_tok_s"),0),
                           fmt(w.get("decode_scheduler_output_tok_s"),0),gauge("running_requests"),queue,gfx])
    g = b["scheduler"]["completion20_to_180"]["telemetry"]
    g_tp8 = a["scheduler"]["completion20_to_180"]["telemetry"]
    peak_a, peak_b = [arm["scheduler"]["windows"]["peak_60s"] for arm in pair]
    drain = b["phases"]["drain"]["telemetry"]
    delta = comp["pd_relative_to_tp8_pct"]
    dpeak = b["scheduler"]["observed_running_peak"]
    rank = "、".join(str(x) for x in b["scheduler"]["ranks_at_simultaneous_peak"])
    tail = [row("整批，每轮验证对应输出 token", lambda x:x["speculation"]["all"]["output_tokens_per_verify_step"],3),
            row("最后 20 个完成请求，每轮验证对应输出 token", lambda x:x["speculation"]["last_20_finishers"]["output_tokens_per_verify_step"],3),
            row("最后一个完成请求，每轮验证对应输出 token", lambda x:x["speculation"]["last_finisher"]["spec_accept_length"],3),
            row("仅剩最后一个请求的时间（秒）", lambda x:x["speculation"]["last_finisher"]["seconds_as_only_unfinished_request"])]
    return f"""# DeepSeek-V4.1-Flash-1017 在八张 MI300X 上的长请求推理

同一批 200 个请求在 TP8 共置下得到 **{fmt(a['official']['output_throughput'])} 输出 token/s**，在 4P4D 分离下得到 **{fmt(b['official']['output_throughput'])} 输出 token/s**。相对 TP8，4P4D 的整批输出吞吐变化为 **{delta['output_tok_s']:+.1f}%**，平均 TTFT 变化为 **{delta['ttft_mean_ms']:+.1f}%**，平均 TPOT 变化为 **{delta['tpot_mean_ms']:+.1f}%**。这些结果来自每种配置各一次的整批测量。

## 工作负载与精度

- 整机 8 张 AMD Instinct MI300X，各 192 GB。官方 SGLang 原生客户端使用 `random-ids`、随机种子 42、固定长度、token ID 输入和流式输出。每个请求输入 50,000 个 token 并实际返回 5,000 个 token。客户端并发上限为 64。
- 对照逐项核对了顺序一致的 200 个独立输入和相同版本的官方客户端。两组各有 200 个独立服务端请求，均以 HTTP 200、原生流结束标志和达到长度上限完成。每组正式计量共 10,000,000 输入 token、1,000,000 输出 token，均按服务端 token 计数。
- 两组的主模型和 DSpark 草稿都采用加载时 FP4 路由专家权重转分块 FP8、Triton MoE、EP1。索引器预填充配置允许满足形状条件的 FP8 打分；解码配置采用 BF16 打分，验证阶段复用 BF16 K。此精度说明来自配置及其实现路径。随机输入吞吐测试没有测模型准确率。
- 上下文上限 67,584，KV 页大小 256，KV dtype 配置为 FP8 E4M3，DSpark 块大小为 5。4P4D 的四张预填充卡使用交错 CP4，四张解码卡使用注意力 DP4，两侧 MoE 均为 TP4。各调度器容量取实机服务启动后的信息。

{table(["角色","TP / 注意力 CP / 注意力 DP","静态显存比例","完整 KV 容量 × 调度器数（token）","滑窗容量 × 调度器数（token）","运行上限 × 调度器数","分块预填充 token"],configs)}

## 整批吞吐与请求延迟

{table(header,results)}

整批输出吞吐取全部 1,000,000 个输出 token 除以官方计时，覆盖预填充、流式解码及最后一个请求的收尾。TTFT 从单请求发起算到收到首 token。TPOT 为该请求首 token 至完成的时间除以后续输出 token 数，然后按请求统计。

## 峰值与并发

{table(header,peaks)}

客户端峰值取官方客户端按首 token 和流式到达间隔重建的 1 秒桶。服务端峰值取调度器累计输出计数的增量除以窗口实长。采样约每 3 秒一次，只接受接近目标时长且没有中途采样断档的窗口。调度器计数可能略过不连续的解码步骤，较长窗口更适合观察可持续水平。

两组峰值窗口承载的工作不同。TP8 的最高 60 秒窗口中，运行请求数在 {fmt(peak_a['running_requests']['min'],0)}–{fmt(peak_a['running_requests']['max'],0)}，调度器记录的未缓存预填充速率为 {fmt(peak_a['prefill_scheduler_uncached_tok_s'],0)} token/s。4P4D 的最高 60 秒窗口中，D 侧运行 {fmt(peak_b['running_requests']['min'],0)}–{fmt(peak_b['running_requests']['max'],0)} 个请求，同时 P 侧处理 {fmt(peak_b['prefill_scheduler_uncached_tok_s'],0)} 个未缓存输入 token/s。若改看第 20 至第 180 个请求完成的跨阶段区间，TP8 与 4P4D 的调度器输出分别为 {fmt(g_tp8['decode_scheduler_output_tok_s'])} 与 {fmt(g['decode_scheduler_output_tok_s'])} token/s。

¹ TP8 记录共置调度器运行请求，含预填充和解码。4P4D 记录同一快照内四个解码调度器的运行数之和。4P4D 的 {dpeak} 个在运行请求分布为 {rank}。客户端在途请求包括仍在排队、预填充或传输的请求。已收首 token 的请求数从回执时间区间精确求重叠，仍可能包含等待解码调度的请求。

## 前缀缓存

两组正式计时前均用首条输入预热一次，生成 32 个 token。每条正式请求的缓存计数在两组间{'完全一致' if comp['same_per_request_cached_counts'] else '存在差异，差异请求数为 '+str(comp['requests_with_different_cached_counts'])}。随机 ID 之间几乎没有可复用前缀。

{table(header,cache)}

## 预填充与解码的时间分布

以客户端最后一次收到某请求首 token 的时刻划分批次。前段包含预填充、排队与已开始的解码，后段为所有剩余请求的解码收尾。下表的计数器速率取阶段内首末采样；运行数、等待数及 GFX 忙碌度取阶段内快照均值。TP8 展示全组，4P4D 的等待数与忙碌度分别列出 P / D。

{table(["部署","阶段","时长（秒）","完成请求","预填充未命中 token/s","解码 token/s","运行请求¹","等待请求","GFX 忙碌度（%）"],stages)}

4P4D 从第 20 到第 180 个请求完成期间，P 侧平均有 {fmt(g['waiting_P']['mean'],1)} 个请求等待，P / D 的平均 GFX 忙碌度分别为 {fmt(g['GFX_busy_P_pct']['mean'],1)}% / {fmt(g['GFX_busy_D_pct']['mean'],1)}%，平均同时运行 {fmt(g['running_requests']['mean'],1)} 个解码请求。这段时间 P 侧排队与 D 侧高利用率并存。最后一个首 token 到达后，4P4D 还需要 {fmt(b['phases']['drain']['duration_s'])} 秒完成剩余 {b['phases']['drain']['finished']} 个请求，P / D 的平均忙碌度为 {fmt(drain['GFX_busy_P_pct']['mean'],1) if drain else '无有效采样'}% / {fmt(drain['GFX_busy_D_pct']['mean'],1) if drain else '无有效采样'}%。阶段数据可以定位排队和收尾；单凭 GFX 忙碌度无法分别量化访存、矩阵计算和传输的耗时。

{table(header,tail)}

每轮验证对应的输出量按该组总输出 token 除以验证轮数之和。收尾行按完成时间选取请求。TP8 的最后一个请求平均每次验证输出 {fmt(a["speculation"]["last_finisher"]["spec_accept_length"],3)} 个 token，仅剩该请求仍在运行的时间占整批 {fmt(100*a["speculation"]["last_finisher"]["seconds_as_only_unfinished_request"]/a["official"]["duration"],1)}%。两组虽然输入相同，调度顺序和模型输出可以不同，表中末条代表各自最后完成的请求。两种部署还存在缓存池、调度和图配置差异，表中变化归于整套部署；这一组实验无法孤立估计拓扑或单个算子的收益。

汇总数据可见 [TP8 共置](tp8-fp8.json)、[4P4D 分离](pd-fp8.json) 和 [配对校验及差值](comparison.json)。
"""


def atomic_write(path, content):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pd", type=Path, help="completed native 4P4D FP8 run")
    parser.add_argument("--tp8", type=Path, help="completed native TP8 FP8 run")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"reports")
    args = parser.parse_args()
    paths = {"tp8":args.tp8, "pd":args.pd}
    if not any(paths.values()):
        parser.error("provide --pd, --tp8 or both")
    arms, private = {}, {}
    for key, path in paths.items():
        if path:
            arms[key], private[key] = extract(path, key)
    payload = {f"{key}-fp8.json":data for key,data in arms.items()}
    markdown = None
    if len(arms) == 2:
        comp = compare_arms(arms, private)
        payload["comparison.json"] = comp
        markdown = report(arms, comp)
    output = {name:json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n" for name,data in payload.items()}
    if markdown:
        output["benchmark.md"] = markdown
    args.out.mkdir(parents=True, exist_ok=True)
    for name, content in output.items():
        atomic_write(args.out/name, content)
    print(", ".join(output))


if __name__ == "__main__":
    main()
