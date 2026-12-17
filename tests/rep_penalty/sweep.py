#!/usr/bin/env python3
"""Step 0.3 repetition-penalty sweep on a deterministic reasoning/coding suite.

    python3 tests/rep_penalty/sweep.py --endpoint http://127.0.0.1:18081 \
        --manifest tests/rep_penalty/manifest.json --out rep_penalty_sweep.json \
        --raw-out raw_rep_penalty.json

Settings: repeat_penalty 1.0 (baseline), 1.2, 1.3, 1.4 with greedy decoding,
thinking enabled, fixed seed. Loop/repetition metrics are computed on
reasoning_content + content. Stdlib only.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "eval_pass1_run", os.path.join(HERE, "..", "eval_pass1", "run.py")
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

SETTINGS = [1.0, 1.2, 1.3, 1.4]
SAFE_MODULES = {
    "collections", "heapq", "bisect", "math", "functools", "itertools",
    "typing", "operator", "re", "string", "array",
}
SAFE_BUILTINS_DROP = {
    "open", "exec", "eval", "compile", "input", "breakpoint",
    "help", "exit", "quit", "globals", "locals", "vars", "dir", "getattr",
    "setattr", "delattr",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_code(code, entry, test_code):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in SAFE_MODULES:
                    return False, f"disallowed import: {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in SAFE_MODULES or node.level:
                return False, f"disallowed import: {node.module}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute not allowed"
        elif isinstance(node, ast.Name) and node.id in {
            "open", "exec", "eval", "compile", "__import__", "input"
        }:
            return False, f"banned name: {node.id}"
    script = (
        "import builtins\n"
        "SAFE = dict(vars(builtins))\n"
        "for _k in (" + ",".join(repr(k) for k in sorted(SAFE_BUILTINS_DROP)) + ",):\n"
        "    SAFE.pop(_k, None)\n"
        f"ns = {{'__builtins__': SAFE}}\n"
        f"exec(compile({code!r}, '<submission>', 'exec'), ns)\n"
        f"assert {entry!r} in ns, 'missing entry {entry}'\n"
        f"test_ns = {{'__builtins__': SAFE, {entry!r}: ns[{entry!r}]}}\n"
        "exec(compile(" + repr(test_code) + ", '<tests>', 'exec'), test_ns)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        try:
            p = subprocess.run(
                [sys.executable, "-I", "-S", "-c", script],
                cwd=td,
                env={"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
                capture_output=True, text=True, timeout=5,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if p.returncode == 0:
        return True, None
    err = (p.stderr or p.stdout or "").strip().splitlines()
    return False, (err[-1] if err else f"exit {p.returncode}")


def chat(endpoint, prompt, max_tokens, decoding, timeout, seed, penalty):
    body = {
        "messages": [
            {"role": "system", "content": base.SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": decoding.get("temperature", 0.0),
        "top_p": decoding.get("top_p", 1.0),
        "top_k": decoding.get("top_k", 0),
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "think": bool(decoding.get("thinking", True)),
        "repeat_penalty": penalty,
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return {"text": "", "reasoning": "", "finish_reason": None,
                "usage": {}, "latency_s": round(time.time() - t0, 3),
                "decode_tps": None, "error": f"{type(e).__name__}: {e}"}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    timings = data.get("timings") or (data.get("usage") or {}).get("timings") or {}
    return {
        "text": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
        "latency_s": round(time.time() - t0, 3),
        "decode_tps": timings.get("predicted_per_second"),
        "prefill_tps": timings.get("prompt_per_second"),
        "model": data.get("model"),
        "error": None,
    }


def segment_loop_stats(text, n=12, min_line_chars=20):
    toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.lower())
    counts = Counter(tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1)))
    max_ngram = max(counts.values()) if counts else 0
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= min_line_chars]
    max_line = max(Counter(lines).values()) if lines else 0
    return max_ngram, max_line


def loop_fields(reasoning, content):
    r_ng, r_line = segment_loop_stats(reasoning)
    c_ng, c_line = segment_loop_stats(content)
    max_ngram = max(r_ng, c_ng)
    max_line = max(r_line, c_line)
    repeat2 = max_ngram >= 2 or max_line >= 2
    return {
        "max_ngram12_repeat": max_ngram,
        "max_line_repeat": max_line,
        "repeat2": bool(repeat2),
        "loop": bool(max_ngram >= 3 or max_line >= 3),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
    }


def grade(task, resp):
    grade_resp = {
        "text": resp.get("text", ""),
        "finish_reason": resp.get("finish_reason"),
        "usage": resp.get("usage"),
        "latency_s": resp.get("latency_s"),
        "error": resp.get("error"),
    }
    if task["kind"] == "code" and not resp.get("error"):
        code = base.code_from_text(resp.get("text", ""))
        ok, err = check_code(code, task["entry"], task["test_code"])
        g = {"id": task["id"], "kind": task["kind"], "passed": ok, "error": err}
    else:
        g = base.grade_task(task, grade_resp)
    g.update(loop_fields(resp.get("reasoning", ""), resp.get("text", "")))
    u = resp.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    g["completion_tokens"] = u.get("completion_tokens")
    g["reasoning_tokens"] = det.get("reasoning_tokens")
    g["content_tokens"] = det.get("content_tokens")
    g["finish_reason"] = resp.get("finish_reason")
    g["latency_s"] = resp.get("latency_s")
    g["decode_tps"] = resp.get("decode_tps")
    g["truncated"] = bool(
        resp.get("finish_reason") == "length"
        or (isinstance(g["completion_tokens"], int)
            and g["completion_tokens"] >= task.get("max_tokens", 10**9))
    )
    return g


def bucket(metrics):
    n = len(metrics)
    passed = sum(1 for g in metrics if g["passed"])
    return {"n": n, "passed": passed,
            "pass@1": round(passed / n, 6) if n else None}


def summarize_setting(tasks, graded, harness_errors):
    reasoning = [g for g in graded if g["kind"] == "qa"]
    coding = [g for g in graded if g["kind"] == "code"]
    n = len(graded)
    tok = [g["completion_tokens"] for g in graded if isinstance(g.get("completion_tokens"), int)]
    ctok = [g["content_tokens"] for g in graded if isinstance(g.get("content_tokens"), int)]
    rtok = [g["reasoning_tokens"] for g in graded if isinstance(g.get("reasoning_tokens"), int)]
    lat = [g["latency_s"] for g in graded if isinstance(g.get("latency_s"), (int, float))]
    tps = [g["decode_tps"] for g in graded if isinstance(g.get("decode_tps"), (int, float))]
    loops = sum(1 for g in graded if g["loop"])
    rep2 = sum(1 for g in graded if g["repeat2"])
    trunc = sum(1 for g in graded if g["truncated"])

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    return {
        "reasoning": {**bucket(reasoning), "score": bucket(reasoning)["pass@1"]},
        "coding": bucket(coding),
        "generation_pass@1": bucket(coding)["pass@1"],
        "repetition_rate": round(rep2 / n, 6) if n else None,
        "loop_rate": round(loops / n, 6) if n else None,
        "truncation_rate": round(trunc / n, 6) if n else None,
        "tasks_with_loop": loops,
        "tasks_with_repeat2": rep2,
        "mean_output_tokens": mean(tok),
        "mean_content_tokens": mean(ctok),
        "mean_reasoning_tokens": mean(rtok),
        "mean_latency_s": mean(lat),
        "total_latency_s": round(sum(lat), 3) if lat else None,
        "mean_decode_tps": mean(tps),
        "harness_errors": harness_errors,
    }


def paired_delta(base_vals, cand_vals, seed=0, boot=4000):
    assert len(base_vals) == len(cand_vals) and base_vals
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    d0 = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(boot))
    lo = bs[int(0.025 * len(bs))]
    hi = bs[int(0.975 * len(bs)) - 1]
    return {"delta": round(d0, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def compare(base_graded, cand_graded, seed=0):
    bt = {g["id"]: g for g in base_graded}
    order = [g["id"] for g in base_graded]
    pass_delta = paired_delta(
        [1.0 if bt[t]["passed"] else 0.0 for t in order],
        [1.0 if {g["id"]: g for g in cand_graded}[t]["passed"] else 0.0 for t in order],
        seed,
    )
    loop_reduction = paired_delta(
        [1.0 if bt[t]["loop"] else 0.0 for t in order],
        [1.0 if {g["id"]: g for g in cand_graded}[t]["loop"] else 0.0 for t in order],
        seed,
    )
    # negate delta so positive = loop reduction
    loop_reduction = {
        "reduction": round(-loop_reduction["delta"], 6),
        "ci95": [round(-loop_reduction["ci95"][1], 6), round(-loop_reduction["ci95"][0], 6)],
    }
    code_ids = [t for t in order if bt[t]["kind"] == "code"]
    pass_delta["coding_only"] = paired_delta(
        [1.0 if bt[t]["passed"] else 0.0 for t in code_ids],
        [1.0 if {g["id"]: g for g in cand_graded}[t]["passed"] else 0.0 for t in code_ids],
        seed,
    )
    return {
        "pass@1_delta": pass_delta,
        "coding_pass@1_delta": pass_delta["coding_only"],
        "loop_reduction": loop_reduction,
        "significant_loop_reduction": loop_reduction["ci95"][0] > 0,
        "significant_pass_regression": pass_delta["ci95"][1] < 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:18081")
    ap.add_argument("--manifest", default=os.path.join(HERE, "manifest.json"))
    ap.add_argument("--out", default="rep_penalty_sweep.json")
    ap.add_argument("--raw-out", default="raw_rep_penalty.json")
    ap.add_argument("--baseline", default="v4a-cal4a-u8")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        assert check_code("def f(x):\n    return x+1\n", "f", "assert f(1)==2\n")[0]
        assert check_code("from collections import OrderedDict\ndef f(x):\n    return x+1\n", "f", "assert f(1)==2\n")[0]
        assert not check_code("import os\ndef f(x):\n    return x\n", "f", "assert f(1)==1\n")[0]
        assert loop_fields("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 " * 3, "")["loop"]
        assert not loop_fields("alpha bravo charlie delta echo foxtrot golf hotel", "alpha bravo")["loop"]
        m = {"tasks": [{"id": "a", "kind": "qa", "answer": "A", "max_tokens": 10, "prompt": "x ANSWER: "}]}
        assert not base.validate_manifest(m)
        print("self-test ok")
        return

    manifest = json.load(open(a.manifest))
    errs = base.validate_manifest(manifest)
    if errs:
        print("manifest errors:", *errs, sep="\n  ", file=sys.stderr)
        sys.exit(2)
    tasks = manifest["tasks"]
    decoding = manifest.get("decoding", {})
    seed = manifest.get("seed", 0)

    all_graded = {}
    all_raw = {}
    setting_summaries = {}
    for penalty in SETTINGS:
        graded = []
        raw_responses = []
        harness_errors = 0
        for task in tasks:
            r = chat(a.endpoint, task["prompt"],
                     task.get("max_tokens", decoding.get("max_tokens", 1024)),
                     decoding, a.timeout, seed, penalty)
            r["id"] = task["id"]
            if r.get("error"):
                harness_errors += 1
            raw_responses.append(r)
            graded.append(grade(task, r))
        key = f"{penalty:.1f}"
        all_graded[key] = graded
        all_raw[key] = raw_responses
        setting_summaries[key] = summarize_setting(tasks, graded, harness_errors)
        print(f"repeat_penalty={key}: coding_pass@1={setting_summaries[key]['generation_pass@1']} "
              f"reasoning={setting_summaries[key]['reasoning']['score']} "
              f"loop_rate={setting_summaries[key]['loop_rate']} "
              f"repeat_rate={setting_summaries[key]['repetition_rate']} "
              f"mean_tok={setting_summaries[key]['mean_output_tokens']} "
              f"mean_lat={setting_summaries[key]['mean_latency_s']}", file=sys.stderr)

    comparisons = {k: compare(all_graded["1.0"], all_graded[k], seed)
                   for k in setting_summaries if k != "1.0"}
    base_s = setting_summaries["1.0"]
    gate = {}
    for k, s in setting_summaries.items():
        if k == "1.0":
            continue
        cmp = comparisons[k]
        tps_ratio = None
        if base_s["mean_decode_tps"] and s["mean_decode_tps"]:
            tps_ratio = round(s["mean_decode_tps"] / base_s["mean_decode_tps"], 4)
        checks = {
            "loop_reduced_significantly": cmp["significant_loop_reduction"],
            "pass_no_significant_regression": not cmp["significant_pass_regression"],
            "coding_pass_drop_le_0.05": (
                cmp["coding_pass@1_delta"]["delta"] >= -0.05
            ),
            "throughput_within_10pct": tps_ratio is not None and tps_ratio >= 0.90,
        }
        checks["approved"] = all(checks.values())
        gate[k] = {"checks": checks, "decode_tps_ratio": tps_ratio}

    out = {
        "step": "0.3",
        "suite": manifest.get("suite", "bcq-rep-penalty-v1"),
        "manifest_sha256": sha256_file(a.manifest),
        "baseline": a.baseline,
        "seed": seed,
        "decoding": {**decoding, "repeat_penalties_tested": SETTINGS},
        "metrics_definition": {
            "reasoning": "8 static multiple-choice QA tasks; separate from coding",
            "coding": "8 hidden-test Python functions/classes via p36-server thinking mode",
            "repetition_rate": "fraction of tasks whose reasoning segment or content segment has a 12-token ngram repeated >=2 or any line (>=20 chars) repeated >=2 (within-segment only)",
            "loop_rate": "fraction of tasks whose reasoning segment or content segment has a 12-token ngram repeated >=3 or any line (>=20 chars) repeated >=3 (within-segment only)",
            "mean_output_tokens": "mean completion_tokens (thinking + final content)",
        },
        "settings": setting_summaries,
        "comparison_to_1.0": comparisons,
        "gate": gate,
        "tasks": {k: all_graded[k] for k in all_graded},
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    with open(a.raw_out, "w") as f:
        json.dump({
            "suite": manifest.get("suite"),
            "manifest_sha256": sha256_file(a.manifest),
            "decoding": decoding,
            "seed": seed,
            "settings": {k: all_raw[k] for k in all_raw},
        }, f, indent=2)
        f.write("\n")
    print(json.dumps({"settings": setting_summaries, "gate": gate}, indent=2))


if __name__ == "__main__":
    main()
