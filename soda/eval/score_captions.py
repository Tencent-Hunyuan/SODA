"""Resumable text-only caption scoring with repository-owned benchmark protocols.

Run: python -m soda.eval.score_captions --config /path/to/judge.json
All endpoints, credentials, machine paths and run artifacts are supplied externally.
"""

import argparse, asyncio, aiohttp, base64, collections, copy, datetime, fcntl
import hashlib, hmac, itertools, json, os, signal, uuid
from pathlib import Path
from urllib.parse import urlencode, parse_qs
from . import (
    score_vcapsbench_omni as vc,
    score_omni_cloze as oc,
    score_ugc_videocap as ugc,
)

CONFIG = {}
MODEL = "gemini-2.5-pro"
D = Path(".")
INPUT_DIR = Path(".")
UGC_DATA_DIR = Path(".")
CONCURRENCY = 16
CACHE_TASK_ID = ""
TERMINAL = {"scored", "content_filter", "auth_error"}


def configure(config):
    global CONFIG, MODEL, D, INPUT_DIR, UGC_DATA_DIR, CONCURRENCY, CACHE_TASK_ID
    CONFIG = dict(config)
    MODEL = config["model"]
    D = Path(config["output_dir"])
    INPUT_DIR = Path(config["input_dir"])
    UGC_DATA_DIR = Path(config["ugc_data_dir"])
    CONCURRENCY = int(config.get("concurrency", 16))
    CACHE_TASK_ID = config.get("cache_task_id", "")
    if CONCURRENCY < 1 or not 1 <= int(config.get("passes", 2)) <= 2:
        raise ValueError("concurrency must be positive; passes must be 1 or 2")
    order = config.get("benchmark_order", [])
    if order and (len(order) != 3 or set(order) != {"omni_cloze", "ugc_videocap", "vcapsbench_omni"}):
        raise ValueError("benchmark_order must contain each caption benchmark exactly once")
    if config.get("cache_task_id_scope", "task") not in {"task", "request"}:
        raise ValueError("cache_task_id_scope must be task or request")
    D.mkdir(parents=True, exist_ok=True)


def select_pending(unique, cache, order):
    pending = [t for k, t in unique.items() if k not in cache or cache[k]["status"] not in TERMINAL]
    if order:
        for benchmark in order:
            selected = [t for t in pending if t["benchmark"] == benchmark]
            if selected:
                return selected
    return pending


def load_cache():
    cache = {}
    for filename in [*CONFIG.get("cache_files", []), str(D / "responses.jsonl")]:
        path = Path(filename)
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if CONFIG.get("retry_prior_auth_errors", False) and path != D / "responses.jsonl" and item.get("status") == "auth_error":
                    continue
                if cache.get(item["key"], {}).get("status") in TERMINAL:
                    continue
                cache[item["key"]] = item
    return cache


def credentials():
    if CONFIG.get("credentials_file"):
        return json.loads(Path(CONFIG["credentials_file"]).read_text())
    return {
        "api_key": os.environ.get("JUDGE_API_KEY", ""),
        "app_id": os.environ.get("JUDGE_APP_ID", ""),
        "app_key": os.environ.get("JUDGE_APP_KEY", ""),
    }


def assign_task_cache_ids(tasks):
    path = D / "task_cache_ids.json"
    ids = json.loads(path.read_text()) if path.exists() else {}
    for task in tasks:
        key = task["key"]
        if key not in ids:
            ids[key] = hashlib.md5(uuid.uuid4().bytes).hexdigest()
        value = ids[key]
        if len(value) != 32 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("cache_task_id must be 32 hexadecimal characters")
        task["cache_task_id"] = value
    if len(set(ids.values())) != len(ids):
        raise ValueError("Different tasks must have distinct cache_task_ids")
    atomic("task_cache_ids.json", ids)


def make_gemini_passthrough_request(task, creds):
    model = CONFIG.get("gemini_model", "gemini-2.5-pro")
    cache_id = hashlib.md5(uuid.uuid4().bytes).hexdigest()
    query = urlencode({
        "provider": "google", "model": model, "api": "gemini_api",
        "dev_mode": "true", "timeout": int(CONFIG.get("timeout", 120)),
        "account_affinity": "disable", "cache_task_id": cache_id,
    })
    headers = {"Content-Type": "application/json",
               "Authorization": f"Bearer {creds['app_id']}:{creds['app_key']}?{query}"}
    contents, system_parts = [], []
    for message in task["body"]["messages"]:
        part = {"text": message["content"]}
        if message["role"] == "system":
            system_parts.append(part)
        elif message["role"] in {"user", "assistant"}:
            contents.append({"role": "model" if message["role"] == "assistant" else "user", "parts": [part]})
        else:
            raise ValueError("Unsupported message role for Gemini text scoring")
    body = {"contents": contents, "generationConfig": {
        "temperature": task["body"]["temperature"],
        "maxOutputTokens": task["body"]["max_tokens"],
    }}
    if system_parts:
        body["systemInstruction"] = {"parts": system_parts}
    return CONFIG["gemini_endpoint"], headers, body


def make_request(task, creds):
    if CONFIG.get("transport") == "gemini_passthrough":
        return make_gemini_passthrough_request(task, creds)
    route = task["route"]
    url = CONFIG["endpoints"][route]
    if route == "data_eval":
        source = CONFIG.get("auth_source", "vcapsbench_omni_eval")
        date = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%a, %d %b %Y %H:%M:%S GMT"
        )
        signed = hmac.new(
            creds["app_key"].encode(),
            f"date: {date}\nsource: {source}".encode(),
            hashlib.sha1,
        ).digest()
        signature = base64.b64encode(signed).decode()
        auth = f'hmac id="{creds["app_id"]}", algorithm="hmac-sha1", headers="date source", signature="{signature}"'
        headers = {
            "Authorization": auth,
            "Date": date,
            "Source": source,
            "Apiversion": CONFIG.get("api_version", "v2.03"),
            "Content-Type": "application/json",
        }
        body = {
            "request_id": str(uuid.uuid4()),
            "model_marker": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "value": task["body"]["messages"][-1]["content"],
                        }
                    ],
                }
            ],
            "params": {
                "generationConfig": {
                    "temperature": 0,
                    "maxOutputTokens": task["body"]["max_tokens"],
                }
            },
            "timeout": CONFIG.get("timeout", 120),
        }
    else:
        token = (
            (creds["app_id"] + ":" + creds["app_key"])
            if CONFIG.get("auth_mode") == "app_pair"
            else creds["api_key"]
        )
        headers = {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        }
        body = dict(task["body"])
    if CONFIG.get("cache_task_id_scope", "task") == "request":
        body["cache_task_id"] = hashlib.md5(uuid.uuid4().bytes).hexdigest()
    else:
        body["cache_task_id"] = task["cache_task_id"]
    return url, headers, body


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(name, obj):
    p = D / name
    t = p.with_name(p.name + ".tmp")
    t.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    os.replace(t, p)


def rows(b):
    return [
        json.loads(s)
        for s in (INPUT_DIR / f"{b}_output.jsonl").read_text().splitlines()
        if s.strip()
    ]


def build():
    tasks = []
    inputs = {b: rows(b) for b in ["vcapsbench_omni", "omni_cloze", "ugc_videocap"]}

    def add(b, i, prompt, limit, meta, system=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": limit,
            "stream": False,
        }
        route = CONFIG.get("routes", {}).get(b, "chat")
        key = hashlib.sha256(
            json.dumps(
                {"route": route, "body": body}, sort_keys=True, ensure_ascii=False
            ).encode()
        ).hexdigest()
        override = CONFIG.get("task_max_tokens_overrides", {}).get(key)
        if override is not None:
            if not isinstance(override, int) or override < 1:
                raise ValueError("Task output limit must be a positive integer")
            body["max_tokens"] = override
            key = hashlib.sha256(
                json.dumps({"route": route, "body": body}, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        tasks.append(
            dict(benchmark=b, task_id=i, key=key, body=body, route=route, meta=meta)
        )

    for i, v in enumerate(inputs["vcapsbench_omni"]):
        for j, qastr in enumerate(v["meta"]["qa"]):
            dim, q, gt = vc._parse_qa_string(qastr)
            if not q or not gt:
                raise ValueError(f"Invalid input QA {i}:{j}")
            add(
                "vcapsbench_omni",
                f"{i}:{j}",
                vc.EVAL_PROMPT.format(caption=v["model_output"], question=q),
                CONFIG.get("vc_max_tokens", 8192),
                dict(
                    input_index=i,
                    qa_index=j,
                    video_id=v["id"],
                    dimension=dim,
                    modality=vc._classify_modality(dim),
                    question=q,
                    gt_answer=gt,
                ),
            )
    for i, v in enumerate(inputs["omni_cloze"]):
        cl = copy.deepcopy(v["meta"]["cloze"])
        for b in cl["blanks"]:
            for k in [
                "answer",
                "distractors",
                "answer_index",
                "answer_key",
                "required_modality",
            ]:
                b.pop(k, None)
        add(
            "omni_cloze",
            str(i),
            oc.INPUT_PROMPT_TEMPLATE.format(
                cloze=json.dumps(cl, ensure_ascii=False),
                number=len(cl["blanks"]),
                prediction=v["model_output"],
                modality="audio-visual",
            ),
            CONFIG.get("oc_max_tokens", 8192),
            dict(input_index=i, video_id=v["id"], n_blanks=len(cl["blanks"])),
            oc.SYSTEM_PROMPT,
        )
    caps = {v["id"]: v["model_output"] for v in inputs["ugc_videocap"]}
    data = UGC_DATA_DIR
    sources = {}
    for dim in [
        "final_caption_qa",
        "back_ground_change_new",
        "object",
        "tone",
        "voice_source",
        "ocr",
    ]:
        f = data / (dim + (".jsonl" if dim == "ocr" else ".json"))
        sources[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
        if dim == "ocr":
            samples = [
                dict(video_id=x["video_id"], answer="\n".join(x["ocr"]))
                for x in [json.loads(s) for s in f.read_text().splitlines()]
            ]
            question = "What on-screen text appears in the video?"
        else:
            x = json.loads(f.read_text())
            samples = x["samples"]
            question = x["question"]
        for j, s in enumerate(samples):
            vid = s["video_id"]
            if vid not in caps:
                continue
            if dim == "ocr":
                prompt = ugc.JUDGE_PROMPT_OCR.format(
                    caption=caps[vid], ocr_text=s["answer"]
                )
            elif s.get("options"):
                prompt = ugc.JUDGE_PROMPT_MCQ.format(
                    caption=caps[vid],
                    question=question,
                    options=", ".join(s["options"]),
                    gt_answer=s["answer"],
                )
            else:
                prompt = ugc.JUDGE_PROMPT.format(
                    caption=caps[vid], question=question, gt_answer=s["answer"]
                )
            add(
                "ugc_videocap",
                f"{dim}:{j}",
                prompt,
                CONFIG.get("ugc_max_tokens", 2048),
                dict(
                    video_id=vid,
                    dimension=dim,
                    category=ugc.DIMENSION_CATEGORY.get(dim, "other"),
                ),
            )
    if CONFIG.get("write_manifests", True):
        atomic("ugc_gt_sources.json", sources)
    return tasks, inputs


def extract(response, route):
    if "candidates" in response:
        candidates = response.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts", []) if candidates else []
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if route == "chat":
        return (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
    for a in response.get("answer", []):
        if a.get("type") == "text" and a.get("value"):
            return a["value"].strip()
    d = response.get("data", {})
    if isinstance(d, dict):
        if "response" in d:
            return d["response"].strip()
        if d.get("choices"):
            return d["choices"][0].get("message", {}).get("content", "").strip()
        if "content" in d:
            return str(d["content"]).strip()
    return ""


def parse(t, raw):
    if t["benchmark"] == "vcapsbench_omni":
        pred = vc._parse_judge_response(raw)
        return pred if pred in ["yes", "no", "unanswerable"] else None
    if t["benchmark"] == "ugc_videocap":
        return ugc._parse_score(raw)
    content = raw
    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].lstrip()
        if content.endswith("```"):
            content = content[:-3].rstrip()
    try:
        p = json.loads(content)
    except Exception:
        i, j = content.find("{"), content.rfind("}")
        if i < 0 or j <= i:
            return None
        try:
            p = json.loads(content[i : j + 1])
        except Exception:
            return None
    return p if oc.check_format(p, t["meta"]["n_blanks"]) else None


def aggregate(tasks, inputs, cache):
    records = collections.defaultdict(list)
    for t in tasks:
        c = cache.get(t["key"], {"status": "pending"})
        m = t["meta"]
        row = {
            **m,
            "task_id": t["task_id"],
            "cache_key": t["key"],
            "status": c["status"],
            "raw_response": c.get("raw_response", ""),
        }
        pred = c.get("prediction")
        if t["benchmark"] == "vcapsbench_omni":
            row.update(
                pred_answer=pred or "error",
                correct=int(pred == m["gt_answer"]),
                answerable=pred in ["yes", "no"],
            )
        elif t["benchmark"] == "omni_cloze":
            row["cloze_prediction"] = pred
        else:
            row["score"] = pred
        records[t["benchmark"]].append(row)
    for b, rs in records.items():
        p = D / (b + "_details.jsonl")
        tmp = p.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
        os.replace(tmp, p)
        ok = [r for r in rs if r["status"] == "scored"]
        if b == "vcapsbench_omni":
            # Existing metric helper counts only status=failed as missing; preserve detailed failure class separately.
            metric_rows = [
                dict(r, status="scored" if r["status"] == "scored" else "failed")
                for r in rs
            ]
            out = {
                "overall": vc._compute_metrics(metric_rows),
                "per_modality": {
                    m: vc._compute_metrics(
                        [r for r in metric_rows if r["modality"] == m]
                    )
                    for m in sorted(set(r["modality"] for r in rs))
                },
                "per_dimension": {
                    d: vc._compute_metrics(
                        [r for r in metric_rows if r["dimension"] == d]
                    )
                    for d in sorted(set(r["dimension"] for r in rs))
                },
            }
        elif b == "omni_cloze":
            out = oc.compute_scores(
                [
                    {
                        **inputs[b][r["input_index"]],
                        "cloze_prediction": r["cloze_prediction"],
                    }
                    for r in ok
                ]
            )
        else:
            cats = collections.defaultdict(list)
            dims = collections.defaultdict(list)
            for r in ok:
                cats[r["category"]].append(r["score"])
                dims[r["dimension"]].append(r["score"])
            pct = lambda d: {
                k: round(round(sum(v) / len(v), 2) * 10, 2)
                for k, v in sorted(d.items())
            }
            cp = pct(cats)
            out = {
                "overall": round(sum(cp.values()) / len(cp), 2) if cp else 0,
                "category_scores": cp,
                "dimension_scores": pct(dims),
                "n_videos": len(inputs[b]),
            }
        out.update(
            judge=MODEL,
            benchmark=b,
            total_tasks=len(rs),
            scored_tasks=len(ok),
            excluded_tasks=len(rs) - len(ok),
            failure_counts=dict(
                collections.Counter(r["status"] for r in rs if r["status"] != "scored")
            ),
        )
        atomic(b + "_summary.json", out)


def content_filtered(data):
    error = (str(data.get("error", "")) + " " + str(data.get("msg", ""))).lower()
    if any(
        s in error
        for s in [
            "content_filter",
            "blocked_reason",
            "prohibited_content",
            "safety filter",
        ]
    ):
        return True
    reasons = [data.get("finish_reason"), (data.get("promptFeedback") or {}).get("blockReason")]
    reasons.extend(c.get("finishReason") for c in data.get("candidates", []) if isinstance(c, dict))
    reasons.extend(
        c.get("finish_reason") for c in data.get("choices", []) if isinstance(c, dict)
    )
    rd = data.get("request_detail") or {}
    resp = rd.get("response") or {}
    if isinstance(resp, dict):
        reasons.extend(
            c.get("finishReason")
            for c in resp.get("candidates", [])
            if isinstance(c, dict)
        )
    return any(
        str(r).lower()
        in ["safety", "content_filter", "prohibited_content", "blocklist"]
        for r in reasons
    )


async def request_once(t, session, creds, pass_number, counters, stop):
    if stop.is_set():
        return None
    url, headers, body = make_request(t, creds)
    cache_id = body.get("cache_task_id") or parse_qs(headers.get("Authorization", "").partition("?")[2]).get("cache_task_id", [None])[0]
    counters["active"] += 1
    counters["peak"] = max(counters["peak"], counters["active"])
    counters["submitted"] += 1
    try:
        try:
            async with session.post(url, headers=headers, json=body) as response:
                status = response.status
                text = await response.text()
                response_headers = {k.lower(): v for k, v in getattr(response, "headers", {}).items()
                                    if k.lower() in {"x-request-id", "x-litellm-call-id", "x-distill-protocol", "x-grayscale-forwarded", "date"}}
            for secret in creds.values():
                if secret:
                    text = text.replace(secret, "[REDACTED]")
            attempt = {
                "http_status": status,
                "body": text,
                "at": now(),
                "pass": pass_number,
                "cache_task_id": cache_id,
                "response_headers": response_headers,
                "request_id": response_headers.get("x-request-id"),
            }
            counters["http"][str(status)] += 1
            try:
                data = json.loads(text)
            except ValueError:
                data = {}
            if not isinstance(data, dict):
                data = {}
            result = dict(
                key=t["key"],
                pass_number=pass_number,
                cache_task_id=cache_id,
                attempts=[attempt],
                at=now(),
                actual_max_tokens=t["body"]["max_tokens"],
            )
            if content_filtered(data):
                return dict(result, status="content_filter")
            if status in [401, 403]:
                stop.set()
                return dict(result, status="auth_error")
            if status == 429 or data.get("code") == 3003:
                return dict(result, status="rate_limited")
            if status == 200:
                try:
                    raw = extract(data, t["route"])
                except Exception:
                    raw = ""
                pred = parse(t, raw)
                return dict(
                    result,
                    status="scored" if pred is not None else "parse_or_gateway_error",
                    prediction=pred,
                    raw_response=raw,
                )
            return dict(result, status="http_error")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            counters["http"][type(e).__name__] += 1
            return dict(
                key=t["key"],
                pass_number=pass_number,
                cache_task_id=cache_id,
                status="network_error",
                attempts=[
                    {
                        "exception_type": type(e).__name__,
                        "at": now(),
                        "pass": pass_number,
                    }
                ],
                at=now(),
            )
    finally:
        counters["active"] -= 1


async def run():
    lock = open(D / "run.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in [signal.SIGTERM, signal.SIGINT]:
        loop.add_signal_handler(sig, stop.set)
    atomic(
        "source_manifest.json",
        {
            path.name: {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in Path(__file__).parent.glob("*.py")
        },
    )
    atomic(
        "input_manifest.json",
        {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in INPUT_DIR.glob("*_output.jsonl")
        },
    )
    tasks, inputs = build()
    if CONFIG.get("cache_task_id_scope", "task") == "task":
        assign_task_cache_ids(tasks)
    atomic("tasks.json", tasks)
    unique = {t["key"]: t for t in tasks}
    cache = {k: v for k, v in load_cache().items() if k in unique}
    for k, v in cache.items():
        if v["status"] == "scored" and parse(
            unique[k], v.get("raw_response", "")
        ) != v.get("prediction"):
            raise ValueError("Cached prediction differs from repository parser")
    inputs = {b: rows(b) for b in ["vcapsbench_omni", "omni_cloze", "ugc_videocap"]}
    successful_at_start = {
        k: hashlib.sha256(
            json.dumps(v, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        for k, v in cache.items()
        if v["status"] == "scored"
    }
    atomic(
        "preserved_success_manifest.json",
        {
            "count": len(successful_at_start),
            "records_sha256": successful_at_start,
            "at": now(),
        },
    )
    atomic(
        "config.json",
        {
            "judge": MODEL,
            "text_only": True,
            "cache_task_id_policy": CONFIG.get("cache_task_id_scope", "task"),
            "transport": CONFIG.get("transport", "legacy"),
            "cache_field_location": "Bearer query" if CONFIG.get("transport") == "gemini_passthrough" else "top-level JSON",
            "account_affinity": "disable" if CONFIG.get("transport") == "gemini_passthrough" else None,
            "concurrency": CONCURRENCY,
            "rate_limiter": None,
            "adaptive_throttle": False,
            "429_cooldown": False,
            "inline_retries": 0,
            "passes": int(CONFIG.get("passes", 2)),
            "repeat_until_complete": bool(CONFIG.get("repeat_until_complete", False)),
            "benchmark_order": CONFIG.get("benchmark_order", []),
            "pass_policy": "retry remaining nonterminal failures; ordered mode completes each benchmark before the next",
            "preserved_successes": len(successful_at_start),
            "content_filter_policy": "terminal, no retry",
            "at": now(),
        },
    )
    creds = credentials()
    counters = dict(active=0, peak=0, submitted=0, http=collections.Counter())
    current_pass = 0
    current_benchmark = None
    pass_planned = 0
    pass_done = 0
    journal = open(D / "responses.jsonl", "a", buffering=1)

    def report(final=False):
        counts = {}
        for b in inputs:
            ts = [t for t in tasks if t["benchmark"] == b]
            counts[b] = {
                "total": len(ts),
                **dict(
                    collections.Counter(
                        cache[t["key"]]["status"] if t["key"] in cache else "pending"
                        for t in ts
                    )
                ),
            }
        stage = (
            "submission_stopped"
            if stop.is_set()
            else (
                "scoring_complete_with_exclusions"
                if final
                and any(x.get("scored", 0) != x["total"] for x in counts.values())
                else "scoring_complete"
                if final
                else "scoring_running"
            )
        )
        state = {
            "stage": stage,
            "judge": MODEL,
            "at": now(),
            "text_only": True,
            "pid": os.getpid(),
            "workers": CONCURRENCY,
            "max_inflight": CONCURRENCY,
            "active_http_requests": counters["active"],
            "peak_active_http_requests": counters["peak"],
            "requests_per_second": "unthrottled",
            "adaptive_throttle": False,
            "cache_task_id_policy": CONFIG.get("cache_task_id_scope", "task"),
            "pass": current_pass,
            "current_benchmark": current_benchmark,
            "repeat_until_complete": bool(CONFIG.get("repeat_until_complete", False)),
            "pass_planned": pass_planned,
            "pass_done": pass_done,
            "submitted_this_run": counters["submitted"],
            "http_attempt_counts": dict(counters["http"]),
            "counts": counts,
            "unique_cached": len(cache),
        }
        atomic("state.json", state)
        print(json.dumps(state), flush=True)

    async def monitor():
        while True:
            await asyncio.sleep(30)
            report()
            journal.flush()
            os.fsync(journal.fileno())

    mon = asyncio.create_task(monitor())
    try:
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=CONCURRENCY, limit_per_host=CONCURRENCY
            ),
            timeout=aiohttp.ClientTimeout(total=CONFIG.get("timeout", 120)),
        ) as session:
            passes = itertools.count(1) if CONFIG.get("repeat_until_complete", False) else range(1, int(CONFIG.get("passes", 2)) + 1)
            for pn in passes:
                if stop.is_set():
                    break
                current_pass = pn
                pending = select_pending(unique, cache, CONFIG.get("benchmark_order", []))
                if not pending:
                    break
                assert not set(successful_at_start).intersection(
                    t["key"] for t in pending
                )
                # Exact request keys are reused while original duplicated scoring slots remain in aggregation.
                buckets = [
                    collections.deque(t for t in pending if t["benchmark"] == b)
                    for b in inputs
                ]
                ordered = []
                while any(buckets):
                    for bucket in buckets:
                        if bucket:
                            ordered.append(bucket.popleft())
                if CONFIG.get("single_pass_order"):
                    rank = {b: i for i, b in enumerate(CONFIG["single_pass_order"])}
                    ordered.sort(key=lambda t: rank[t["benchmark"]])
                atomic(
                    f"pass_{pn}_manifest.json",
                    {
                        "at": now(),
                        "count": len(ordered),
                        "keys": [t["key"] for t in ordered],
                    },
                )
                current_benchmark = ordered[0]["benchmark"] if CONFIG.get("benchmark_order") else "mixed"
                queue = asyncio.Queue()
                for t in ordered:
                    queue.put_nowait(t)
                pass_planned = len(ordered)
                pass_done = 0
                report()

                async def worker():
                    nonlocal pass_done
                    while not stop.is_set():
                        try:
                            t = queue.get_nowait()
                        except asyncio.QueueEmpty:
                            return
                        r = await request_once(t, session, creds, pn, counters, stop)
                        if r is not None:
                            cache[r["key"]] = r
                            journal.write(json.dumps(r, ensure_ascii=False) + "\n")
                            pass_done += 1
                        queue.task_done()

                await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
                journal.flush()
                os.fsync(journal.fileno())
                report()
                aggregate(tasks, inputs, cache)
                atomic(
                    f"pass_{pn}_completion.json",
                    {
                        "at": now(),
                        "planned": pass_planned,
                        "done": pass_done,
                        "stop_requested": stop.is_set(),
                        "counts": dict(
                            collections.Counter(
                                cache[t["key"]]["status"]
                                for t in ordered
                                if t["key"] in cache
                            )
                        ),
                    },
                )
                if CONFIG.get("repeat_until_complete") and not stop.is_set() and select_pending(unique, cache, []):
                    delay = float(CONFIG.get("retry_pass_delay_seconds", 0))
                    if delay > 0:
                        atomic("retry_wait.json", {"at": now(), "after_pass": pn, "delay_seconds": delay})
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=delay)
                        except asyncio.TimeoutError:
                            pass
    finally:
        mon.cancel()
        journal.flush()
        os.fsync(journal.fileno())
        journal.close()
    assert all(
        hashlib.sha256(
            json.dumps(cache[k], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        == v
        for k, v in successful_at_start.items()
    )
    aggregate(tasks, inputs, cache)
    report(True)
    atomic(
        "completion.json",
        {
            "at": now(),
            "all_slots_attempted": all(t["key"] in cache for t in tasks),
            "all_slots_scored": all(cache.get(t["key"], {}).get("status") == "scored" for t in tasks),
            "planned_passes_finished": (not select_pending(unique, cache, CONFIG.get("benchmark_order", [])) or (not CONFIG.get("repeat_until_complete", False) and current_pass == int(CONFIG.get("passes", 2))))
            and pass_done == pass_planned
            and not stop.is_set(),
            "stop_requested": stop.is_set(),
            "successful_cache_preserved": True,
            "judge": MODEL,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help="External JSON configuration; keep credentials outside the repository",
    )
    args = parser.parse_args()
    configure(json.loads(Path(args.config).read_text()))
    try:
        asyncio.run(run())
    except BaseException as error:
        atomic("failure.json", {"at": now(), "type": type(error).__name__})
        raise


if __name__ == "__main__":
    main()
