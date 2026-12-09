#!/usr/bin/env python3
"""Model-generated calibration chat file (cal3): every assistant turn that ends a doc is written by a model.

Sources, all disjoint from eval6 (which uses hermes rows 0-199, SWE-agent rows 0-99, UltraChat, MATH-500):
  agent   prompt-only rows of the q36 rendered_prompts.txt (agent/source/language/translation, think + nothink)
  smol    HuggingFaceTB/smoltalk 'all' train, cut before the last assistant turn
  tools   NousResearch/hermes-function-calling-v1 func_calling rows 200+, cut before the first gpt turn
  swe     nebius/SWE-agent-trajectories rows 100+, cut before a random assistant turn (eval6 clipping)
The generator is any llama-server on PORT (here GSQ-RCO Q2_K_XL, the closest-to-BF16 build the BC-250 runs).
Resumable: finished docs are kept in OUT.jsonl; OUT (P36_IMATRIX_PROMPT format) is rewritten at the end.

  python3 gen_calib.py --port 18432 --out ~/bcq-eval6/cal3/chat_gen.txt
"""
import argparse, json, os, random, sys, urllib.error, urllib.request

sys.path.insert(0, os.path.expanduser('~/q36/.worktrees/bcq/tests/eval6'))
from build_eval6 import Renderer, rows  # cached datasets-server fetcher + model chat template

NOTHINK, THINK = '<think>\n\n</think>\n\n', '<think>\n'


def gen(port, prompt, n):
    req = dict(prompt=prompt, n_predict=n, temperature=1.0, top_p=0.95, top_k=20, stop=['<|im_end|>'], cache_prompt=False)
    r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion', json.dumps(req).encode()), timeout=3600)
    return json.load(r)['content']


def jobs(a, R):
    rng = random.Random(0)
    t = open(a.agent, encoding='utf-8', errors='replace').read()
    ag = []
    for x in t.split('===== P36_IMATRIX_PROMPT')[1:]:
        if '=====\n' not in x:
            continue
        h, b = x.split('=====\n', 1)
        b = b.rstrip('\n')
        if b.endswith('<think>'):
            ag.append((h.split()[0], b + '\n', 'think'))
        elif b.endswith('</think>'):
            ag.append((h.split()[0], b + '\n\n', 'nothink'))
    rng.shuffle(ag)
    out = [(f'agent-{i}', p, m) for i, (_, p, m) in enumerate(ag[:a.n_agent])]

    for i, r in enumerate(rows(a.cache, 'HuggingFaceTB/smoltalk', 'all', 'train', 5000, a.n_smol)):
        msgs = [{'role': m['role'], 'content': m['content']} for m in r['messages']]
        last = max((k for k, m in enumerate(msgs) if m['role'] == 'assistant'), default=None)
        if last:
            mode = 'think' if i % 2 else 'nothink'
            out.append((f'smol-{i}', R.render(msgs[:last]) + '<|im_start|>assistant\n' + (THINK if i % 2 else NOTHINK), mode))

    rmap = {'system': 'system', 'human': 'user', 'gpt': 'assistant', 'tool': 'tool'}
    for i, r in enumerate(rows(a.cache, 'NousResearch/hermes-function-calling-v1', 'func_calling', 'train', 200, a.n_tools)):
        msgs = [{'role': rmap[m['from']], 'content': m['value']} for m in r['conversations']]
        k = next((k for k, m in enumerate(msgs) if m['role'] == 'assistant'), None)
        if k:
            out.append((f'tools-{i}', R.render(msgs[:k]) + '<|im_start|>assistant\n' + NOTHINK, 'nothink'))

    def clip(s, n): return s if len(s) <= n else s[:n] + '\n[...truncated...]'
    for i, r in enumerate(rows(a.cache, 'nebius/SWE-agent-trajectories', 'default', 'train', 100, a.n_swe)):
        msgs = []
        for t in r['trajectory']:
            if t['role'] == 'system': msgs.append({'role': 'system', 'content': clip(t.get('system_prompt') or t.get('text') or '', 1500)})
            elif t['role'] == 'user': msgs.append({'role': 'user', 'content': clip(t['text'], 500)})
            else: msgs.append({'role': 'assistant', 'content': t['text']})
        ks = [k for k, m in enumerate(msgs) if m['role'] == 'assistant']
        if ks:
            k = rng.choice(ks[:12])  # keep the prefix inside a few thousand tokens
            out.append((f'swe-{i}', R.render(msgs[:k]) + '<|im_start|>assistant\n' + NOTHINK, 'nothink'))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=18432)
    p.add_argument('--out', required=True)
    p.add_argument('--agent', default=os.path.expanduser('~/q36/gguf-tools/imatrix/dataset/rendered_prompts.txt'))
    p.add_argument('--model-dir', default=os.path.expanduser('~/bcq-models/qwen4-35b-bcq-short-v3'))
    p.add_argument('--cache', default=os.path.expanduser('~/bcq-eval6'))
    p.add_argument('--n-agent', type=int, default=100)
    p.add_argument('--n-smol', type=int, default=60)
    p.add_argument('--n-tools', type=int, default=40)
    p.add_argument('--n-swe', type=int, default=40)
    p.add_argument('--max-think', type=int, default=1024)
    p.add_argument('--max-nothink', type=int, default=768)
    a = p.parse_args()

    todo = jobs(a, Renderer(a.model_dir))
    done = {}
    if os.path.exists(a.out + '.jsonl'):
        done = {d['id']: d for d in map(json.loads, open(a.out + '.jsonl'))}
    print(f'{len(todo)} docs, {len(done)} already done', flush=True)
    with open(a.out + '.jsonl', 'a') as f:
        for i, (did, prompt, mode) in enumerate(todo):
            if did in done:
                continue
            try:
                g = gen(a.port, prompt, a.max_think if mode == 'think' else a.max_nothink)
            except urllib.error.HTTPError as e:
                if e.code != 400:  # 400 = prompt longer than the server's -c; drop that doc, keep the rest
                    raise
                print(f'[{i + 1}/{len(todo)}] {did} SKIP: {e.read().decode(errors="replace")[:160]}', flush=True)
                continue
            done[did] = d = dict(id=did, text=prompt + g + '<|im_end|>\n')
            f.write(json.dumps(d) + '\n'); f.flush()
            print(f'[{i + 1}/{len(todo)}] {did} {mode} +{len(g)} chars', flush=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for did in (d for d, _, _ in todo if d in done):
            f.write(f'===== P36_IMATRIX_PROMPT {did} gen =====\n{done[did]["text"]}')
    print(f'{a.out}: {sum(d in done for d, _, _ in todo)} of {len(todo)} docs', flush=True)


if __name__ == '__main__':
    main()
