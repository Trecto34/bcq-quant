#!/usr/bin/env python3
"""Fit the lm_head hot/cold bucket from the teacher reference (`BCQREF1` eval6 dump).

The head input is RMS-normalised, so per-row weight norm alone cannot tell which vocab
rows ever matter. The teacher's own top-4096 logits per eval position can: weight each
record by its softmax over those 4096 entries and you get, per vocab row, the probability
mass it actually carries over 122,880 positions. Hot = the rows carrying that mass.

  head_bucket.py weights   -> writes lm_head_mass.npy (f64[V]) + prints candidate cuts
  head_bucket.py simpack   -> builds a pack dir whose head has the cold rows quantised to
                              4 bits and rounded back into the same q8r container, so the
                              real runtime + eval6 gate can score the layout with no kernel
                              or loader change at all
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

REF = "/home/server/bcq-eval6/eval6.ref.bin"
MODEL = "/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8"
OUT = "/home/server/bcq-eval6/lm_head_mass.npy"


def weights(path=OUT, ref=REF, stride=2):
    with open(ref, "rb") as f:
        assert f.read(8) == b"BCQREF1\0"
        k, v, n = struct.unpack("<iii", f.read(12))
        rec_i32 = k * 2 + 1   # ids[k], log-probs[k], target log-prob
        mass = np.zeros(v, dtype=np.float64)
        done = 0
        for r0 in range(0, n, 128 * stride):
            want = min(128 * stride, n - r0)
            f.seek(20 + r0 * rec_i32 * 4)
            buf = np.fromfile(f, dtype=np.int32, count=want * rec_i32)
            if len(buf) != want * rec_i32:
                break
            a = buf.reshape(want, rec_i32)
            for i in range(0, want, stride):
                ids = a[i, :k]
                lp = a[i, k:2 * k].view(np.float32)
                mass += np.bincount(ids, weights=np.exp(lp.astype(np.float64)), minlength=v)
            done += (want + stride - 1) // stride
    mass /= max(done, 1)
    np.save(path, mass)
    order = np.argsort(-mass)
    cum = np.cumsum(mass[order]) / mass.sum()
    print(f"records used {done}, total mass {mass.sum():.3f}, rows with zero mass {int((mass == 0).sum())}")
    for target in (0.95, 0.99, 0.995, 0.999, 0.9999):
        cut = int(np.searchsorted(cum, target)) + 1
        print(f"  hot {cut:7d} rows ({cut / len(mass) * 100:5.2f}%) carries {target * 100:.2f}% of teacher mass"
              f"  -> cold at 4.125 bpw saves {saved_mib(cut, len(mass)):.0f} MiB")
    return mass


def saved_mib(hot, vocab, k_bytes=2048, hot_bpw=8.125, cold_bpw=4.125):
    full = vocab * k_bytes * 8.125 / 8 / 2 ** 20
    new = (hot * hot_bpw + (vocab - hot) * cold_bpw) * k_bytes / 8 / 2 ** 20
    return full - new


def unpack_q8r(blob_u8, N, K):
    ng = K // 128
    u32 = blob_u8.view(np.uint32)
    cw = (N * K) // 4
    codes = u32[:cw].view(np.int8).reshape(N, K)
    sc = u32[cw:].view(np.uint16)[: N * ng].view(np.float16).reshape(N, ng)
    return codes, sc


def pack_q8r(codes, scales):
    cu = np.ascontiguousarray(codes, dtype=np.int8).view(np.uint32).reshape(-1)
    su = np.ascontiguousarray(scales, dtype=np.float16).view(np.uint16).reshape(-1)
    if len(su) & 1:
        su = np.concatenate([su, np.zeros(1, dtype=np.uint16)])
    blob = np.concatenate([cu, su.view(np.uint32)])
    rem = len(blob) % 16
    if rem:
        blob = np.concatenate([blob, np.zeros(16 - rem, dtype=np.uint32)])
    return blob.view(np.uint8)


def quant4_cold(codes, scales, rows, bits=4):
    """Round the listed rows to a `bits`-bit symmetric per-group grid, then express the
    result back on the q8r int8 grid with the original scales, so the container is unchanged
    and only the values carry the bucketing loss."""
    K = codes.shape[1]
    ng = K // 128
    for r in rows:
        v = codes[r].astype(np.float32).reshape(ng, 128) * scales[r].astype(np.float32)[:, None]
        amax = np.abs(v).max(axis=1, keepdims=True) + 1e-30
        levels = (1 << (bits - 1)) - 1
        step = amax / levels
        q = np.clip(np.rint(v / step), -levels, levels) * step
        c = np.rint(q / np.maximum(scales[r].astype(np.float32)[:, None], 1e-30))
        codes[r] = np.clip(c, -127, 127).astype(np.int8).reshape(-1)
    return codes


def simpack(mass_path, out_dir, target=0.999, bits=4, model=MODEL):
    mass = np.load(mass_path)
    order = np.argsort(-mass)
    cum = np.cumsum(mass[order]) / mass.sum()
    hot = int(np.searchsorted(cum, target)) + 1
    hot_rows = set(int(x) for x in order[:hot])
    print(f"hot {hot} rows ({hot / len(mass) * 100:.2f}%), saved {saved_mib(hot, len(mass)):.0f} MiB at cold {bits} bit")

    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(model):
        dst = os.path.join(out_dir, name)
        if os.path.lexists(dst):
            continue
        if name in ("bcq.json", "head.safetensors"):
            continue
        os.symlink(os.path.join(model, name), dst)
    with open(os.path.join(model, "bcq.json")) as f:
        meta = json.load(f)
    entry = next(v for v in meta["tensors"].values() if v["file"] == "head.safetensors")
    with open(os.path.join(model, entry["file"]), "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
    off = list(hdr[entry["key"]]["data_offsets"])
    with open(os.path.join(model, entry["file"]), "rb") as f:
        f.seek(base + off[0])
        blob = np.frombuffer(f.read(off[1] - off[0]), dtype=np.uint8).copy()
    N, K = entry["shape"]
    codes, scales = unpack_q8r(blob, N, K)
    cold = np.array([r for r in range(N) if r not in hot_rows], dtype=np.int64)
    quant4_cold(codes, scales, cold, bits=bits)
    new_blob = pack_q8r(codes, scales)
    assert len(new_blob) == len(blob), (len(new_blob), len(blob))
    # head.safetensors also carries embed_tokens_bf16, so copy the container whole and patch the
    # lm_head byte range in place; rewriting the header would drop the embedding table.
    dst = os.path.join(out_dir, entry["file"])
    src_file = os.path.join(model, entry["file"])
    if os.path.lexists(dst):
        os.unlink(dst)
    import shutil
    shutil.copyfile(src_file, dst)
    with open(dst, "r+b") as f:
        f.seek(base + off[0])
        f.write(new_blob.tobytes())
        f.seek(0, os.SEEK_END)
        size = f.tell()
    assert size == os.path.getsize(src_file), (size, os.path.getsize(src_file))
    with open(os.path.join(out_dir, "bcq.json"), "w") as f:
        json.dump(meta, f)
    print(f"wrote {out_dir} (head {len(new_blob)} B, cold rows {len(cold)} at {bits} bit)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("weights", "simpack"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--pack", default="/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8-head4")
    ap.add_argument("--target", type=float, default=0.999)
    ap.add_argument("--bits", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "weights":
        weights(path=a.out)
    else:
        simpack(a.out, a.pack, target=a.target, bits=a.bits)
