"""Test real bilingual chat requests over the vLLM PD router, with deterministic case-level grading."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import runpy
import secrets
import statistics
import sys
from threading import Barrier
import time
from urllib.error import HTTPError
from urllib.request import Request

pd = runpy.run_path(str(Path(__file__).with_name("check-pd.py")))


def cases():
    items = []

    def add(key, prompt, reference, history=(), prose=False):
        messages = [{"role": r, "content": t} for r, t in history] + [{"role": "user", "content": prompt}]
        if not prose:
            messages[-1]["content"] += ("\n只回复含所要求字段的 JSON，不用代码围栏。" if any(ord(c) > 255 for c in prompt)
                                       else "\nReply with just the requested JSON object, without code fences.")
        items.append(dict(id=key, messages=messages, reference=reference, grading="facts" if prose else "json"))

    long_records = []
    exceptions = {7: ("青竹甲", "渝北", 17), 255: ("白露乙", "苏州", 29), 504: ("海岬丙", "厦门", 11)}
    for n in range(1, 513):
        status = "冷链例外" if n in exceptions else "日常复核"
        batch, site, minutes = exceptions.get(n, (f"普件{n:03d}", ("长沙","宁波","太原")[n % 3], n % 43 + 1))
        long_records.append(f"{n:03d}｜{status}｜批号{batch}｜点位{site}｜占用{minutes}分钟")
    add("warehouse-long", "请交接本班次冷链例外，忽略日常复核。按记录顺序给出两个数组“批号”“点位”，"
        "用整数“总分钟”汇总这些例外的占用时间。记录如下：\n" + "\n".join(long_records),
        {"批号":["青竹甲","白露乙","海岬丙"],"点位":["渝北","苏州","厦门"],"总分钟":57})
    add("release-version","请给服务“渝北·计费”选择最高稳定版本。2.9.9 稳定，2.11.0-rc1 候选，"
        "2.10.0 稳定。按数字比较版本号，给出原样的“服务”和“版本”。",{"服务":"渝北·计费","版本":"2.10.0"})
    add("temperature","冷链规则要求温度严格高于8.0°C才报异常。青禾A为8.0°C，青禾B为8.4°C，青禾C为7.9°C。"
        "给出批号数组“异常”和超限批次“数量”。",{"异常":["青禾B"],"数量":1})
    add("refund","实付120.00元（含不可退运费8.00元），退两件商品，每件退款17.50元。"
        "以整数分给出“退款分”“剩余实付分”。",{"退款分":3500,"剩余实付分":8500})
    add("midnight","工单“沪宁线—夜间检修”从北京时间12月3日23:48到12月4日00:17。"
        "返回原样的“工单”和整数“耗时分钟”。",{"工单":"沪宁线—夜间检修","耗时分钟":29})
    add("logistics","交接表两行：已取消｜陕A-071｜西安；已放行｜陕A-017｜西安。"
        "提取已放行记录的“车牌”和“城市”。",{"车牌":"陕A-017","城市":"西安"})
    add("unit-volume","实验名“β批次·夜班”。2.5升溶液，每瓶装满125毫升。"
        "给出原样的“实验”和整数“满瓶数”。",{"实验":"β批次·夜班","满瓶数":20})
    add("inventory-update","更正：损坏数是3件，请重新计算。按件给“可售”，按箱给“整箱”，每箱5件。",
        {"可售":32,"整箱":6},[("user","昆明仓原有40件，已售5件，另有2件损坏。"),
                                ("assistant","按初始记录，可售33件。")])
    add("unicode-contact","为寄送方建档。付款方叫李海，寄送方名为 José Muñoz，寄件地为 杭州·滨江。"
        "按原样提取“寄送方”和“寄件地”。",{"寄送方":"José Muñoz","寄件地":"杭州·滨江"})
    add("oncall","A database alarm fired at 01:45 UTC. Runbook: before 02:00 UTC, page DB-Night; "
        "at or after 02:00 page DB-Day. Storage alarms go to Store. Return team and severity. Severity is P2.",
        {"team":"DB-Night","severity":"P2"})
    add("freight","A truck weighs 8.5 metric tonnes empty and carries 2,750 kg of cargo. A bridge permits at "
        "most 11,000 kg. Return gross_kg as an integer and allowed as a JSON boolean.",{"gross_kg":11250,"allowed":False})
    add("access","A policy approves a request only when both fields manager_approved and training_current are true. "
        "K17: true/false; K21: true/true; K29: false/true. Return the approved IDs in list approved.",
        {"approved":["K21"]})
    add("billing","Three line items at 12.50 USD each receive a single 5.00 USD discount on the order. "
        "Tax is zero. Return net_cents as an integer and currency as the ISO code.",{"net_cents":3250,"currency":"USD"})
    add("incident-order","Order these log events by UTC: alert 09:08:03, deployment 09:04:51, restart 09:07:59. "
        "Return the event names as list events and the integer seconds between restart and alert as gap_s.",
        {"events":["deployment","restart","alert"],"gap_s":4})
    add("delivery-change","Revision: ship to Dock B instead. Keep the existing order ID and the number of cartons. "
        "Return order, dock, cartons.",{"order":"SO-071","dock":"Dock B","cartons":6},
        [("user","Prepare order SO-071 for Dock A. It contains six cartons."),
         ("assistant","Order SO-071 is queued for Dock A with six cartons.")])
    add("timezone","The support handoff begins at 18:30 UTC on December 3. Tokyo is UTC+9. Return Tokyo "
        "day_of_month as an integer and time in 24-hour HH:MM.",{"day_of_month":4,"time":"03:30"})
    add("customer-note","给客户用一两句中文发取件提醒。必须原样包含取件码 K-401、地点“南门前台”、"
        "截止时间“18:30”。请用自然语言，别用JSON。",{"all":["K-401","南门前台","18:30"],"han_min":8},prose=True)
    add("status-note","Write a short English handover note including the exact ticket OPS-42, service "
        "search-api, and planned restart time 17:45 UTC. The restart is scheduled for later.",
        {"all":["OPS-42","search-api","17:45 UTC"],"any":["scheduled","planned","will","due","set to","upcoming","pending","at 17:45"],"latin_words_min":6},prose=True)
    add("stock-utf8","盘点表有“未确认：港口甲”和“已确认：港口乙”。"
        "客户只要已确认仓名，以及原样备注“换箱完成✓”。用字段“仓名”和“备注”。",{"仓名":"港口乙","备注":"换箱完成✓"})
    add("storage","A backup is 3 GiB, split into 256 MiB chunks with no compression. Use 1024 MiB/GiB. "
        "Return chunks, chunk_mib and total_mib as integers.",{"chunks":12,"chunk_mib":256,"total_mib":3072})
    return items


def unique_object(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON field {k!r}")
        out[k] = v
    return out


def read_json(text):
    def invalid_number(value):
        raise ValueError(f"Invalid JSON number {value}")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid_number)


def json_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_equal(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_equal(x,y) for x,y in zip(a,b))
    return a == b


def grade(case, content):
    if case["grading"] == "json":
        try:
            parsed = read_json(content)
            return {"correct_keys_values_and_types": json_equal(parsed, case["reference"])}, parsed
        except ValueError as e:
            return {"valid_json": False}, str(e)
    import re
    spec = case["reference"]
    checks = {f"contains:{word}": word in content for word in spec["all"]}
    if "any" in spec:
        checks["scheduling_language"] = any(word.lower() in content.lower() for word in spec["any"])
    if "han_min" in spec:
        checks["written_chinese"] = len(re.findall(r"[\u3400-\u9fff]",content)) >= spec["han_min"]
    if "latin_words_min" in spec:
        checks["written_english"] = len(re.findall(r"[A-Za-z]{2,}",content)) >= spec["latin_words_min"]
    return checks, None


def text_errors(text):
    found = set()
    for ch in text:
        n = ord(ch)
        if n == 0xfffd or 0xd800 <= n <= 0xdfff or (n < 32 and ch not in "\r\n\t") or 0x7f <= n <= 0x9f:
            found.add(f"U+{n:04X}")
    for marker in ("ï¿½", "â€™", "â€œ", "â€", "Ã©", "Ã±", "ðŸ"):
        if marker in text:
            found.add(marker)
    return sorted(found)


def snapshot_value(row, field, value):
    if row.get(field) is not None and row[field] != value:
        raise ValueError(f"{field} changed within SSE stream")
    row[field]=value


def read_chat(response, row, started):
    if response.headers.get_content_type() != "text/event-stream":
        raise ValueError("Expected SSE")
    contents, reasoning, token_ids = [], [], []
    frames = 0
    def event(data):
        nonlocal frames
        if row.get("done"):
            raise ValueError("Additional data after [DONE]")
        if data == "[DONE]":
            row["done"] = True
            return
        obj = read_json(data)
        if obj.get("error"):
            raise ValueError(str(obj["error"])[:400])
        if obj.get("object") != "chat.completion.chunk" or not obj.get("id"):
            raise ValueError("Expected chat.completion.chunk with an id")
        snapshot_value(row, "response_id", obj["id"])
        frames += 1
        if (ids := obj.get("prompt_token_ids")) is not None:
            if not isinstance(ids,list) or not all(type(i) is int and i>=0 for i in ids):
                raise ValueError("Malformed prompt token IDs")
            snapshot_value(row, "prompt_token_count", len(ids))
            snapshot_value(row, "prompt_token_sha256_le_uint32", pd["digest"](ids))
        if row.get("usage") is not None:
            raise ValueError("Payload followed final usage")
        if obj.get("usage") is not None:
            if obj["choices"] or not row.get("finish_reason"):
                raise ValueError("Expected a final usage-only frame after finish")
            row["usage"] = obj["usage"]
        for choice in obj["choices"]:
            if choice.get("index") != 0 or row.get("finish_reason"):
                raise ValueError("Unexpected choice or additional choice after finish")
            delta = choice["delta"]
            if delta.get("tool_calls") or (delta.get("role") and delta["role"]!="assistant"):
                raise ValueError("Unexpected tool call or role")
            for k, parts in (("content",contents),("reasoning",reasoning),("reasoning_content",reasoning)):
                if (v := delta.get(k)) is not None:
                    if not isinstance(v,str):
                        raise ValueError(f"Invalid {k} field")
                    parts.append(v)
                    if k == "content" and v and "first_content_s" not in row:
                        row["first_content_s"] = time.monotonic()-started
            if (ids := choice.get("token_ids")) is not None:
                if not isinstance(ids,list) or not all(type(i) is int and i>=0 for i in ids):
                    raise ValueError("Malformed output token IDs")
                token_ids.extend(ids)
            if choice.get("finish_reason") is not None:
                row["finish_reason"] = choice["finish_reason"]
    lines = []
    try:
        for raw in response:
            # Split only on byte LF: JSON strings may contain U+0085/2028 or U+2029.
            line = raw.decode("utf-8", "strict").removesuffix("\n").removesuffix("\r")
            if not line:
                if lines:
                    event("\n".join(lines))
                    lines.clear()
            elif line.startswith("data:"):
                lines.append(line[5:].removeprefix(" "))
            elif not line.startswith(":"):
                raise ValueError("Unexpected SSE field")
        if lines:
            raise ValueError("Truncated SSE event (missing terminating blank line)")
    finally:
        row.update(content="".join(contents), reasoning="".join(reasoning), sse_frames=frames,
                   returned_output_ids=len(token_ids), output_token_sha256_le_uint32=pd["digest"](token_ids))


def perform(args, model, case, row, barrier=None):
    if barrier:
        barrier.wait(timeout=30)
    started=time.monotonic()
    row["start_unix_s"]=time.time()
    body={"model": model, "messages":case["messages"], "temperature":0, "max_tokens":args.max_tokens,
          "stream":True,"stream_options":{"include_usage":True},"return_token_ids":True,
          "include_reasoning":True,"chat_template_kwargs":{"thinking":False},"cache_salt":secrets.token_hex(24)}
    req=Request(f"http://127.0.0.1:{args.router_port}/v1/chat/completions",
                json.dumps(body, ensure_ascii=False).encode("utf-8"), {"Content-Type":"application/json"})
    try:
        with pd["CLIENT"].open(req,timeout=args.timeout) as response:
            row["http_status"]=response.status
            read_chat(response,row,started)
        usage=row.get("usage") or {}
        n=row["returned_output_ids"]
        c=row["content"]; checks, parsed=grade(case,c)
        row["semantic_checks"]=checks
        if parsed is not None:
            row["parsed_result_or_error"]=parsed
        checked_text=c+"".join([row.get("reasoning","")])
        if case["grading"]=="json" and not isinstance(parsed,str):
            checked_text+=json.dumps(parsed,ensure_ascii=False)
        row["unicode_flags"]=text_errors(checked_text)
        row["response_checks"]={"http_200":row["http_status"]==200,"done":row.get("done") is True,
            "finish_stop":row.get("finish_reason")=="stop","nonempty_answer":bool(c.strip()),
            "valid_utf8_and_no_flagged_corruption":not row["unicode_flags"],
            "no_reasoning_with_thinking_disabled":not row.get("reasoning","").strip(),
            "usage_matches_returned_ids":0<n<=args.max_tokens and n==usage.get("completion_tokens"),
            "prompt_accounted":row.get("prompt_token_count",0)>0 and row["prompt_token_count"]==usage.get("prompt_tokens"),
            "usage_total":(usage.get("prompt_tokens",0)+usage.get("completion_tokens",0))==usage.get("total_tokens")}
        row["passed"]=all(checks.values()) and all(row["response_checks"].values())
    except Exception as exc:
        text=f"{type(exc).__name__}: {exc}"
        if isinstance(exc,HTTPError):
            text+=" "+exc.read(400).decode("utf-8","backslashreplace")
        row.update(passed=False,error=text)
    finally:
        row.update(end_unix_s=time.time(),wall_s=time.monotonic()-started)
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--router-port",type=int,default=32053)
    ap.add_argument("--prefill-port",type=int,default=32051)
    ap.add_argument("--decode-port",type=int,default=32052)
    ap.add_argument("--model")
    ap.add_argument("--concurrency",type=int,default=16)
    ap.add_argument("--max-tokens",type=int,default=160)
    ap.add_argument("--timeout",type=float,default=300)
    args=ap.parse_args()
    if min(args.max_tokens,args.timeout,args.concurrency)<=0:
        ap.error("timeout, max tokens and concurrency must be positive")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tasks=cases()
    report={"status":"running","start_unix_s":time.time(),"case_count":len(tasks),"concurrency":args.concurrency,
            "router_port":args.router_port,"path":"/v1/chat/completions","temperature":0,"thinking":False,
            "max_tokens":args.max_tokens,"cases":[],
            "grading":"Exact typed JSON including Unicode field values, or stated factual checks on natural-language replies. "
                      "Invalid UTF-8, replacement characters, C1 controls, common mojibake signatures and unpaired surrogates fail."}
    save=lambda:pd["save"](report,args.output)
    save()
    try:
        pd["get"](args.router_port,"/health")
        lists=[[x["id"] for x in json.loads(pd["get"](port,"/v1/models"))["data"]]
               for port in (args.prefill_port,args.decode_port)]
        model=args.model or next(x for x in lists[0] if x in lists[1])
        if not all(model in members for members in lists):
            raise ValueError("Model missing from P or D")
        report["model"]=model
        versions=[json.loads(pd["get"](port,"/version"))["version"] for port in (args.prefill_port,args.decode_port)]
        report["versions_prefill_decode"]=versions
        if not all(v.split("+")[0]=="0.34.0" for v in versions):
            raise ValueError(f"Unexpected versions: {versions}")
        n=min(len(tasks),args.concurrency)
        barrier=Barrier(n)
        t=time.monotonic()
        report["measurement_start_unix_s"]=time.time()
        with ThreadPoolExecutor(max_workers=n) as pool:
            jobs={}
            for i,case in enumerate(tasks):
                fields=json.dumps(case["messages"],ensure_ascii=False,separators=(",",":")).encode()
                row={"id":case["id"],"grading":case["grading"],"reference":case["reference"],
                     "messages_sha256_utf8":hashlib.sha256(fields).hexdigest(),"messages":case["messages"]}
                jobs[pool.submit(perform,args,model,case,row,barrier if i<n else None)]=i
            order={}
            for job in as_completed(jobs):
                row=job.result();order[jobs[job]]=row
                report["cases"]=[r for _,r in sorted(order.items())]
                print(f"{len(order)}/{len(jobs)} {row['id']}: {'PASS' if row['passed'] else 'FAIL'}",
                      file=sys.stderr, flush=True)
                save()
        report["measurement_end_unix_s"]=time.time()
        report["wall_s"]=time.monotonic()-t
        rows=report["cases"]; active=peak=0
        for _,delta in sorted([(r['start_unix_s'],1) for r in rows]+[(r['end_unix_s'],-1) for r in rows]):
            active+=delta;peak=max(peak,active)
        report["client_inflight_peak"]=peak
        report["passed_cases"]=sum(r["passed"] for r in rows)
        report["failed_ids"]=[r["id"] for r in rows if not r["passed"]]
        report["all_checked_output_tokens"]=sum(r["returned_output_ids"] for r in rows
            if r.get("response_checks",{}).get("usage_matches_returned_ids"))
        report["complete_usage_cases"]=sum(bool(r.get("response_checks",{}).get("usage_matches_returned_ids")) for r in rows)
        first=[r["first_content_s"] for r in rows if "first_content_s" in r]
        report["median_time_to_first_visible_content_s"]=statistics.median(first) if first else None
        report["status"]="passed" if not report["failed_ids"] else "failed"
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
    report["end_unix_s"]=time.time()
    save()
    print(f"{report['status']}: {args.output}", file=sys.stderr)
    return 0 if report["status"]=="passed" else 1


if __name__=="__main__":
    sys.exit(main())
