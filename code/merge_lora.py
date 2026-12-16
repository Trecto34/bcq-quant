"""Merge a PEFT-style LoRA (lora_A [r,in], lora_B [out,r]) into BF16 safetensors shards, fp32 accumulate.

usage: merge_lora.py SRC_DIR ADAPTER OUT_DIR [--scale S] [--prefix-from model.layers. --prefix-to model.language_model.layers.]
Shards without a LoRA target are hard-linked (same filesystem); never write into OUT_DIR shards in place.
"""
import argparse, os, shutil
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path); ap.add_argument("adapter", type=Path); ap.add_argument("out", type=Path)
ap.add_argument("--scale", type=float, help="default alpha/rank from adapter metadata")
ap.add_argument("--prefix-from", default="model.layers.")
ap.add_argument("--prefix-to", default="model.language_model.layers.")
a = ap.parse_args()

lora = load_file(a.adapter)
m = safe_open(a.adapter, "pt").metadata() or {}
scale = a.scale if a.scale is not None else float(m["alpha"]) / float(m["rank"])
ren = lambda k: a.prefix_to + k[len(a.prefix_from):] if k.startswith(a.prefix_from) else k
todo = {ren(k[:-len(".lora_A")]): k[:-len(".lora_A")] for k in lora if k.endswith(".lora_A")}
print(f"scale={scale} targets={len(todo)}")
a.out.mkdir(parents=True, exist_ok=True)
for f in sorted(a.src.iterdir()):
    dst = a.out / f.name
    if dst.exists(): continue
    if f.suffix != ".safetensors":
        (shutil.copytree if f.is_dir() else shutil.copy2)(f, dst); continue
    t, hit = load_file(f), 0
    for k in list(t):
        p = k.removesuffix(".weight")
        if p in todo:
            q = todo.pop(p)
            d = scale * (lora[q + ".lora_B"].float() @ lora[q + ".lora_A"].float())
            assert d.shape == t[k].shape, (k, d.shape, t[k].shape)
            t[k] = (t[k].float() + d).to(t[k].dtype); hit += 1
    if hit:
        save_file(t, dst.with_suffix(".tmp"), metadata={"format": "pt"}); os.replace(dst.with_suffix(".tmp"), dst)
        print(f"merged {hit:3d} -> {f.name}")
    else:
        os.link(f, dst)
assert not todo, f"unmatched LoRA targets: {sorted(todo)[:5]}"
print("MERGE_OK")
