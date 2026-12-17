#!/usr/bin/env python3
"""Deterministic pass@1 coding/tool-call eval + separate static QA score.

Run against an OpenAI-compatible p36-server endpoint:
    python3 tests/eval_pass1/run.py --endpoint http://127.0.0.1:18081 \
        --manifest tests/eval_pass1/manifest.json --out report.json --raw-out raw.json

Re-grade saved responses without inference:
    python3 tests/eval_pass1/run.py --responses raw.json --manifest ... --out report.json

Stdlib only. QA and generation scores stay separate; code tests run in an isolated
subprocess with a timeout; tool calls are schema/JSON graded; loops and truncation
are measured per response.
"""
import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter

SYSTEM = "You are a precise assistant. Follow the requested output format exactly."


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def validate_manifest(m):
    errs = []
    ids = set()
    for t in m.get("tasks", []):
        tid = t.get("id")
        if not tid or tid in ids:
            errs.append(f"bad/duplicate id: {tid!r}")
        ids.add(tid)
        if not t.get("prompt"):
            errs.append(f"{tid}: missing prompt")
        kind = t.get("kind")
        if kind not in ("qa", "code", "tool"):
            errs.append(f"{tid}: bad kind {kind!r}")
        if kind == "qa":
            if not re.fullmatch(r"[A-J]", str(t.get("answer", ""))):
                errs.append(f"{tid}: bad qa answer")
            if "ANSWER:" not in t.get("prompt", ""):
                errs.append(f"{tid}: prompt lacks ANSWER: format instruction")
        elif kind == "code":
            if not t.get("entry") or not t.get("test_code"):
                errs.append(f"{tid}: missing entry/test_code")
            prompt, tests = t.get("prompt", ""), t.get("test_code", "")
            if tests and tests in prompt:
                errs.append(f"{tid}: hidden tests leaked into prompt")
            for line in tests.splitlines():
                if line.strip() and line.strip() in prompt:
                    errs.append(f"{tid}: hidden test line leaked into prompt")
        elif kind == "tool":
            if not isinstance(t.get("expect"), dict):
                errs.append(f"{tid}: missing expect object")
    if not m.get("tasks"):
        errs.append("manifest has no tasks")
    return errs


def chat(endpoint, prompt, max_tokens, decoding, timeout, seed):
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": decoding.get("temperature", 0.0),
        "top_p": decoding.get("top_p", 1.0),
        "top_k": decoding.get("top_k", 0),
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "think": bool(decoding.get("thinking", False)),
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
        return {
            "text": "",
            "finish_reason": None,
            "usage": None,
            "latency_s": round(time.time() - t0, 3),
            "error": f"{type(e).__name__}: {e}",
        }
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "text": msg.get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
        "latency_s": round(time.time() - t0, 3),
        "error": None,
        "raw_id": data.get("id"),
        "model": data.get("model"),
    }


def code_from_text(text):
    blocks = re.findall(r"```[A-Za-z0-9_+.-]*[ \t]*\r?\n?(.*?)```", text, re.S)
    return (blocks[-1] if blocks else text).strip() + "\n"


def check_student_code(code, entry, test_code):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    banned_names = {"open", "exec", "eval", "compile", "__import__", "input"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "imports not allowed in suite submissions"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, "dunder attribute not allowed"
        if isinstance(node, ast.Name) and node.id in banned_names:
            return False, f"banned name: {node.id}"
    script = (
        "import builtins\n"
        "SAFE = dict(vars(builtins))\n"
        "for _k in ('open','exec','eval','compile','__import__','input','breakpoint','help','exit','quit'):\n"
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
                capture_output=True,
                text=True,
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if p.returncode == 0:
        return True, None
    err = (p.stderr or p.stdout or "").strip().splitlines()
    return False, (err[-1] if err else f"exit {p.returncode}")


def extract_json(text, expected_keys=None):
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    for m in re.finditer(r"```(?:json)?[ \t]*\r?\n?(.*?)```", text, re.S):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    dec = json.JSONDecoder()
    found = []
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(obj, dict):
            if expected_keys and not set(expected_keys).issubset(obj):
                continue
            found.append(obj)
    return found[-1] if found else None


def match_expected(actual, exp):
    if isinstance(exp, dict) and any(k in exp for k in ("ci_contains", "ci_in", "eq_any")):
        if "ci_contains" in exp:
            a = str(actual).lower()
            return all(str(x).lower() in a for x in exp["ci_contains"])
        if "ci_in" in exp:
            return str(actual).strip().lower() in [str(x).lower() for x in exp["ci_in"]]
        if "eq_any" in exp:
            return any(actual == x or str(actual) == str(x) for x in exp["eq_any"])
    if isinstance(exp, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(exp.keys()):
            return False
        return all(match_expected(actual[k], exp[k]) for k in exp)
    if exp is None:
        return actual is None
    if isinstance(exp, bool):
        return actual is exp
    return str(actual) == str(exp)


def loop_stats(text):
    toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text.lower())
    max_ngram = 0
    if len(toks) >= 8:
        counts = Counter(tuple(toks[i:i + 8]) for i in range(len(toks) - 7))
        max_ngram = max(counts.values())
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    max_line = max(Counter(lines).values()) if lines else 0
    return {
        "max_ngram8_repeat": max_ngram,
        "max_line_repeat": max_line,
        "loop": max_ngram >= 3 or max_line >= 3,
    }


def grade_task(task, resp):
    text = resp.get("text") or ""
    kind = task["kind"]
    out = {"id": task["id"], "kind": kind, "passed": False, "error": None}
    if resp.get("error"):
        out["error"] = "transport: " + resp["error"]
        return out
    if kind == "qa":
        m = re.findall(r"ANSWER:\s*([A-J])\b", text, re.I)
        got = m[-1].upper() if m else None
        out["got"] = got
        out["expected"] = task["answer"]
        out["passed"] = got == task["answer"]
    elif kind == "code":
        code = code_from_text(text)
        ok, err = check_student_code(code, task["entry"], task["test_code"])
        out["passed"], out["error"] = ok, err
    elif kind == "tool":
        exp = task["expect"]
        obj = extract_json(text, expected_keys=list(exp.keys()))
        out["got"] = obj
        if obj is None:
            out["error"] = "no JSON object found"
        else:
            out["passed"] = match_expected(obj, exp)
            if not out["passed"]:
                out["error"] = "schema/value mismatch"
    usage = resp.get("usage") or {}
    comp = usage.get("completion_tokens")
    fr = resp.get("finish_reason")
    trunc = fr == "length" or (
        isinstance(comp, int) and task.get("max_tokens") is not None and comp >= task["max_tokens"]
    )
    out["finish_reason"] = fr
    out["completion_tokens"] = comp
    out["latency_s"] = resp.get("latency_s")
    out["truncated"] = bool(trunc)
    out.update(loop_stats(text))
    return out


def summarize(tasks, graded, harness_errors=0):
    qa = [g for g in graded if g["kind"] == "qa"]
    code = [g for g in graded if g["kind"] == "code"]
    tool = [g for g in graded if g["kind"] == "tool"]
    gen = code + tool

    def bucket(items):
        n = len(items)
        p = sum(1 for x in items if x["passed"])
        return {"n": n, "passed": p, "pass@1": round(p / n, 6) if n else None}

    def score(items):
        b = bucket(items)
        return {"n": b["n"], "correct": b["passed"], "score": b["pass@1"]}

    n = len(graded)
    tok = [g["completion_tokens"] for g in graded if isinstance(g.get("completion_tokens"), int)]
    loops = sum(1 for g in graded if g["loop"])
    trunc = sum(1 for g in graded if g["truncated"])
    return {
        "qa": score(qa),
        "generation": {
            "n": len(gen),
            "passed": sum(1 for x in gen if x["passed"]),
            "pass@1": round(sum(1 for x in gen if x["passed"]) / len(gen), 6) if gen else None,
            "code": bucket(code),
            "tool": bucket(tool),
        },
        "loops": {
            "n": n,
            "tasks_with_loop": loops,
            "loop_rate": round(loops / n, 6) if n else None,
            "truncated": trunc,
            "truncation_rate": round(trunc / n, 6) if n else None,
            "mean_completion_tokens": round(sum(tok) / len(tok), 3) if tok else None,
        },
        "harness_errors": harness_errors,
    }


def self_test():
    code = "def add(a, b):\n    return a + b\n"
    assert check_student_code(code, "add", "assert add(2, 3) == 5\n")[0]
    assert not check_student_code("import os\ndef add(a,b): return 0\n", "add", "assert add(1,2)==3\n")[0]
    assert match_expected({"name": "get_weather", "arguments": {"city": "Lisbon", "unit": "c"}},
                          {"name": "get_weather", "arguments": {
                              "city": {"ci_contains": ["lisbon"]},
                              "unit": {"ci_in": ["c", "celsius"]}}})
    assert match_expected({"tool": None, "answer": 391}, {"tool": None, "answer": {"eq_any": [391, "391"]}})
    assert extract_json('noise {"name":"x","arguments":{}} tail', ["name"]) == {"name": "x", "arguments": {}}
    assert loop_stats("a b c d e f g h " * 3)["loop"]
    assert grade_task({"id": "q", "kind": "qa", "answer": "A", "max_tokens": 16},
                      {"text": "ANSWER: A", "finish_reason": "stop", "usage": {"completion_tokens": 2}})["passed"]
    assert grade_task({"id": "q", "kind": "qa", "answer": "A", "max_tokens": 16},
                      {"text": "ANSWER: A", "finish_reason": "length", "usage": {"completion_tokens": 16}})["truncated"]
    print("self-test ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json"))
    p.add_argument("--endpoint")
    p.add_argument("--responses", help="raw response JSON to grade without inference")
    p.add_argument("--out", required=False)
    p.add_argument("--raw-out", required=False)
    p.add_argument("--baseline", default="v4a-cal4a-u8")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    m = json.load(open(a.manifest))
    errs = validate_manifest(m)
    if errs:
        print("manifest errors:", *errs, sep="\n  ", file=sys.stderr)
        sys.exit(2)
    if a.validate_only:
        print(f"manifest ok: {len(m['tasks'])} tasks ({a.manifest}, sha256 {sha256_file(a.manifest)})")
        return

    if a.responses:
        raw = json.load(open(a.responses))
        responses = raw["responses"] if isinstance(raw, dict) else raw
        by_id = {r["id"]: r for r in responses}
    else:
        if not a.endpoint:
            p.error("--endpoint or --responses required")
        responses = []
        for task in m["tasks"]:
            r = chat(
                a.endpoint,
                task["prompt"],
                task.get("max_tokens", m.get("decoding", {}).get("max_tokens", 96)),
                m.get("decoding", {}),
                a.timeout,
                m.get("seed", 0),
            )
            r["id"] = task["id"]
            responses.append(r)
        by_id = {r["id"]: r for r in responses}
        raw_path = a.raw_out
        if raw_path:
            with open(raw_path, "w") as f:
                json.dump({"suite": m.get("suite"), "model_label": a.baseline,
                           "manifest_sha256": sha256_file(a.manifest),
                           "decoding": m.get("decoding"), "seed": m.get("seed", 0),
                           "responses": responses}, f, indent=2)
                f.write("\n")

    graded = [grade_task(t, by_id.get(t["id"], {"error": "missing response"})) for t in m["tasks"]]
    harness_errors = sum(1 for r in responses if r.get("error"))
    report = {
        "suite": m.get("suite", "bcq-pass1-v1"),
        "suite_version": m.get("version", 1),
        "baseline": a.baseline,
        "manifest_sha256": sha256_file(a.manifest),
        "seed": m.get("seed", 0),
        "decoding": m.get("decoding", {}),
        "grade_rule": {
            "qa": "ANSWER: <letter> exact letter match; reported separately from generation",
            "code": "extract last fenced Python block; hidden assert tests in isolated subprocess (5s timeout; no imports/dunders)",
            "tool": "extract JSON object; exact tool name + strict expected argument schema/value rules",
            "loop": "loop if an 8-token ngram repeats >=3 times or a nonempty line repeats >=3 times",
            "truncation": "finish_reason == length OR completion_tokens >= max_tokens",
        },
        "metrics": summarize(m["tasks"], graded, harness_errors),
        "tasks": graded,
    }
    s = json.dumps(report, indent=2) + "\n"
    if a.out:
        with open(a.out, "w") as f:
            f.write(s)
    print(s, end="")
    if harness_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
