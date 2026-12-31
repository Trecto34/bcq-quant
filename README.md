# BCQ: a quant format built for the AMD BC-250

![BCQ: the BC-250-native weight format](docs/banner.svg)

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Runtime: PreonStar](https://img.shields.io/badge/runtime-PreonStar-orange.svg)](https://github.com/Trecto34/PreonStar)
[![Models: Hugging Face](https://img.shields.io/badge/models-Hugging%20Face-yellow.svg)](https://huggingface.co/Trecto)
[![Format: BCQ v3](https://img.shields.io/badge/format-BCQ%20v3-green.svg)](RESULTS.md)

**Not a GGUF.** BCQ is a mixed-codec weight format for the AMD BC-250
(gfx1013, 16 GB shared GDDR6), and [PreonStar](https://github.com/Trecto34/PreonStar)
is the only engine that loads it. Built for developers who want 35B-class
quality on one small board: a 35B-A3B MoE runs in 11.81 GiB at 94 t/s decode,
144 t/s with MTP.

Updates: [@Trecto34 on X](https://x.com/Trecto34) · Questions: [Discussions](https://github.com/Trecto34/bcq-quant/discussions)

<details>
<summary>Table of contents</summary>

- [Why BCQ](#why-bcq)
- [Quick start](#quick-start)
- [BCQ v4 (new)](#bcq-v4-new)
- [Models](#models)
- [What's in a BCQ model](#whats-in-a-bcq-model)
- [Results: Qwen4-35B-A3B](#results-qwen4-35b-a3b)
- [Limits](#limits)
- [Quantize a model yourself](#quantize-a-model-yourself)
- [Repository map](#repository-map)
- [Contributing](#contributing)
- [License](#license)

</details>

## Why BCQ

The BC-250 gives you 14.84 GiB of unified memory, RDNA2 without int8 dot
products or matrix cores, and a decode step bound by weight bandwidth rather
than math. That is a hard place to put a 35B MoE, and uniform 4-bit wastes most
of it: the router sends each token to a handful of experts.

BCQ spends bits where they lower KL divergence: each MoE expert gets a codec
from a ladder (`q8r` → `q6r` → `nf4b` → `pv3` → `pv25` → `pv2`), chosen by a
knapsack over measured routing mass and sensitivity, while the trunk layers
that hurt most when quantized stay at high precision. The container is laid out
for the BC-250's packed-FP16 path (XCOAL, `f16vec2` decode) instead of a generic
GPU. The short build lands at 11.81 GiB with non-chat KLD 0.118; the 500K build
fits a full 500K context in ~10.2 GiB at 2.27 bpw.

## Quick start

You don't need this repo to run a model. Get the engine and the weights (this
example uses the base Qwen4 pack; any pack in [Models](#models) runs the same
way):

```sh
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar && make
hf download Trecto/Qwen4-35B-A3B-BCQ --local-dir models/Qwen4-35B-A3B-BCQ
./p36-server --vulkan -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 --port 8000
```

Board setup (Mesa/RADV, governor, UMA split) is in PreonStar's
[`docs/hardware/bc250.md`](https://github.com/Trecto34/PreonStar/blob/main/docs/hardware/bc250.md).
The Qwen4 v3.0 packs need PreonStar tag `bcq-v3.0` (`4882b3d`) or newer; older
binaries refuse the bucketed head instead of running it wrongly. The
Inkling-2-Mini pack needs `022569d` or newer.

## BCQ v4 (new)

BCQ v4 is the default recipe for Qwen4-35B-A3B. It has the size of BCQ-M v3 (12.43 GiB) and is closer to BF16:

| KL vs BF16 (lower is better) | BCQ-M v3 | BCQ v4 |
|---|---|---|
| eval6, assistant tokens, PreonStar on a BC-250 | 0.0539 | **0.0477** |
| eval6, assistant tokens, Python evaluator | 0.0531 | **0.0462** |
| thinking test (thinking + answer tokens), Python evaluator | 0.1042 | **0.0753** |

Two things changed: a 2x2 matrix per weight group inside the same scale byte (`code/bcq_spinor.py`), and calibration on
Qwen4's own answers with thinking. Evidence and limits: [DECISIONS.md](DECISIONS.md) section 10.

**To run it** (needs PreonStar [`v2026.12.30`](https://github.com/Trecto34/PreonStar/releases/tag/v2026.12.30) or newer, Vulkan):

```sh
hf download Trecto/Qwen4-35B-A3B-BCQ-M --exclude "ple/ple_ngram_q8_0.gguf" --exclude "vision/*" --local-dir models/Qwen4-35B-A3B-BCQ-M
./p36-server --vulkan -m models/Qwen4-35B-A3B-BCQ-M --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 --port 8000
```

For an older PreonStar, or for `--cuda`, add `--revision v3` to the download.

**To get the v4 quantizer:**

```sh
git clone https://github.com/Trecto34/bcq-quant.git && cd bcq-quant     # or: git pull
uv venv ~/bcq/.venv && bash install.sh
hf download Qwen/Qwen4-35B-A3B --local-dir ~/bcq/src                    # BF16 source, 113.6 GB
```

**To quantize with it** (times from an RTX 3080 10 GB):

```sh
WORK=~/bcq/work-NAME bash pipeline_v4.sh text    # ~25 min, once per base model; a BC-250 (BC250=user@host) writes the answers
WORK=~/bcq/work-NAME bash pipeline_v4.sh quant   # ~2 h, output in $WORK/q_alloc_bcq_v4; resumes after a stop
WORK=~/bcq/work-NAME bash pipeline_v4.sh test    # ~17 min, eval6 + thinking test
```

`text` starts from the `cal4a` corpus in `~/bcq/work-cal4a`, and `test` needs the eval6 files in `~/bcq/eval6`. Neither is
in this repo. `bench/make_cal4a.py` builds the corpus; without eval6, run only `text` and `quant`.

**To pack it**, use the commands in [Quantize a model yourself](#quantize-a-model-yourself) with `--qdir $WORK/q_alloc_bcq_v4 --stats $WORK/stats`. `bcq_pack.py`
sees the v4 format by itself and writes `format_version` 2. It needs `--expert-scales u8`.

**Watch the quantization GPU.** The first v4 run of the Heavy Deckard 2.0 fine-tune on the RTX 3080 had one wrong matrix out of 20,480
(layer 8, expert 81). It took the assistant KL from 0.018 to 0.259, with no error message. That run was not published. The same code
gave a good result on the second run (0.0142), so a one-time GPU error is possible, but it is not proven. The quantizer now compares
each result with its BF16 weights. It prints `BROKEN` and calculates a bad result again, up to 3 tries, then it stops. If you see
`BROKEN`, test the GPU memory.

**A fine-tune** has its own answers and references: set `SRC`, `PACK`, `THINK`, `REF64` and `EVAL6_REF` (see the top of
`pipeline_v4.sh`).

## Models

Published BCQ packs, all runnable in PreonStar:

| pack | base model |
|---|---|
| [Qwen4-35B-A3B-BCQ-M](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ-M) | Qwen/Qwen4-35B-A3B (best quality; BCQ v4 on `main`, v3 on the `v3` branch) |
| [Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ) | Qwen/Qwen4-35B-A3B (the reference pack, v3.0) |
| [Qwen4-35B-A3B-abliterated-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-abliterated-BCQ) | orcarouter/Qwen4-35B-A3B-abliterated |
| [Qwen4-35B-A3B-Unbound-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Unbound-BCQ) | nokeepai/Qwen4-35B-A3B-Unbound |
| [Swift-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Swift-Qwen4-35B-A3B-BCQ) | ukisai/Swift-Qwen4-35B-A3B |
| [ThinkingCap-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ) | bottlecapai/ThinkingCap-Qwen4-35B-A3B |
| [Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ) | banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF |
| [Inkling-2-Mini-BCQ](https://huggingface.co/Trecto/Inkling-2-Mini-BCQ) | thinkingmachines/Inkling-2-Mini + Adaptive-Harmonic sidecar |

Each pack's card has its own quality and speed tables.

## What's in a BCQ model

Each MoE expert gets a codec based on how often the router picks it. The
trunk layers that hurt most when quantized stay at high precision.

| codec | bpw (incl. scale metadata) | used for |
|---|---|---|
| `q8r` | 8.125 | attention, shared expert, router, hyper-connections, indexer, PLE projections |
| `q6r` | 6.125 | GatedDeltaNet |
| `nf4b` | 4.125 | hot experts |
| `pv3` | 3.125 | warm-hot experts (2D pair-VQ, 64-entry codebook) |
| `pv25` | 2.625 | warm experts (2D pair-VQ, 32-entry codebook) |
| `pv2` | 2.125 | cold experts (2D pair-VQ, 16-entry codebook) |

- **Expert pipeline:** experts are Walsh-Hadamard rotated (WHT-32) and
  GPTQ-calibrated. A knapsack spends the bit budget where it lowers KL
  divergence most. Routed experts average 2.67 bpw. Group scales are `u8`
  plus one f16 super-scale per output row (V5-2A), which reclaims ~180 MiB
  that goes back into weights.
- **Fast decode:** pair-VQ decodes straight into `f16vec2`. Weights are stored
  in the wave-coalesced XCOAL layout, which suits the BC-250's packed-FP16 path.
- **Files:** the model is a directory (`manifest.json` + `.bin` payloads), plus
  a 10.13 GiB Q4 per-layer n-gram embedding table (`ple_ngram.bin`) that is
  `mmap`'d from disk, not held on the GPU.
- **Output head:** frequency-bucketed `lm_head` (hot rows `q8r`, cold rows
  `nf4b`; 99.5% of the probability mass keeps 8 bits). Optional extras: an MTP
  draft head (`mtp.safetensors`, 260 MiB) and a FlashHead-clustered variant.

## Results: Qwen4-35B-A3B

How close it stays to BF16 (KLD over the top 64 logits, held-out text):

| build | expert bpw | KLD all / non-chat | top-1 match all / non-chat | GPU resident |
|---|---|---|---|---|
| **short-v3 (released)** | 2.67 | 0.203 / **0.118** | 86.9% / 89.2% | 11.97 GiB |
| 500K-v3 | 2.27 | 0.283 / 0.177 | 84.1% / 86.6% | ~10.2 GiB |
| 500K-v3 + polish | 2.27 | 0.278 / 0.176 | 84.4% / 86.7% | ~10.2 GiB |
| control: `nf4b` on every expert | 4.1 | 0.063 | 93.9% | doesn't fit |

On one BC-250, against `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` GGUF at the same
~12 GiB:

| | BCQ short-v3 | NanoPlus-V3 GGUF |
|---|---|---|
| WikiText-2 PPL (`-c 512`, 10,200 tok) | **6.95 ± 0.19** | 7.41 ± 0.20 |
| Decode, MTP off | **93.4–95.3 t/s** | 85.5–87.6 t/s |
| Decode, MTP draft 5 | 134.8–142.7 t/s (117.2 @ 24K) | — |
| Needle-in-a-haystack | PASS at 31K, 41K, 123K | — |

**BCQ-M (`--preset bcq-m`)** spends the room up to 12.43 GiB on experts (2.836 bpw) and keeps the v3.0
head. On the BC-250 (p36 eval6, 120 chunks) it cuts assistant-turn KL from 0.0631 to 0.0539 (paired 95% CI
of the gain [+0.0076, +0.0110]), lifts assistant top-1 from 92.91% to 93.55%, and WikiText-2 PPL goes from 6.78 to 6.70.
pass@1 stays 1.0/1.0 and decode speed is the same (100.1 vs 100.9 t/s at 2K, MTP off). The cost is free
memory: at a filled 131K context it has 218 MiB of UMA left (BCQ-S: 758 MiB) and decodes at 70.9 vs 78.1 t/s,
so BCQ-S (v3.0) stays the long-context choice.

Full ledger, including the post-P9 v4 builds (u8 scales, bucketed head) and the
fine-tune / Inkling-2-Mini packs: [RESULTS.md](RESULTS.md).

## Limits

- **It is lossy.** The KLD target was ≤ 0.05, and short-v3 is at 0.203
  overall. Code, reasoning and docs track BF16 closely (KLD 0.055–0.075). Chat
  and multilingual text lose the most. The next lever is distillation on a
  rented GPU ([DECISIONS.md](DECISIONS.md) §5.1).
- **Two architectures are supported today.** Qwen4-35B-A3B goes through
  `bcq_quant.py` with the recipe in `code/recipes/qwen4_moe.json`; Inkling-2-Mini
  (a 24-layer looped MoE) has its own end-to-end pipeline in
  `code/bcq_inkling2.py`. Fine-tunes of a supported base go through
  `code/merge_lora.py` and the same pipeline. A new architecture needs a recipe
  and small code changes: `bcq_pack_mtp.py` still assumes Qwen4's shard layout.
- **Speeds are from a modded board.** The BC-250 behind these numbers has the
  optional 40-CU unlock and runs PreonStar's GPU governor. A stock 24-CU board
  is slower.

## Quantize a model yourself

**You need:**

- **GPU (minimum/recommended):** 8 GB VRAM minimum with `BCQ_VRAM_MARGIN_GIB`
  set conservatively (~1.0–1.5 GiB) so GPU-resident caches fall back to pinned
  host RAM; 10–12 GB+ recommended (RTX 3080 10 GB used). P4 peaks at 5.81 GiB
  with `mlp_cache=pinned` or 6.93 GiB with `mlp_cache=cuda` (1.11 GiB); P5
  peaks at 4.57–4.63 GiB even with `prefix_cache=cuda` (0.50 GiB).
- **System RAM (minimum/recommended):** 24–32 GB minimum (Linux with fast
  NVMe swap/zram), 32 GB+ recommended. Startup RSS is ~5.8 GB; runtime needs
  the residual streams (`S.h`), one active layer's CPU staging (`Wall` FP32),
  one prefetched next layer (~2–3 GB), one in-flight async save, and pinned
  fallback buffers (~1.1–1.6 GB page-locked RAM if VRAM is tight). The
  quantizer works one layer at a time.

| resource | hard floor (tight / pinned fallback) | recommended (full GPU cache + overlap) | what breaks below floor |
|---|---|---|---|
| GPU VRAM | 8 GB (headless / light desktop) | 10–12 GB+ | P4 peaks at 5.81 GiB (pinned) / 6.93 GiB (GPU cache); < 8 GB risks CUDA OOM without changing `--hchunk`/`--bs` |
| System RAM | 24 GB (+ zram/swap) | 32 GB+ | startup RSS (~5.8 GB) + streams + CPU `Wall`/prefetch (~2–3 GB) + pinned buffers trigger `systemd-oomd` on 16 GB |

A 6 GB card is right on the edge: P5 fits (~4.6 GiB), while P4 (~5.81 GiB
peak before display/CUDA context overhead) will likely OOM unless `--hchunk`
or `--bs` is lowered, which changes GPTQ results. 16 GB RAM is very tight and
prone to `systemd-oomd` kills or thrash unless headless, with swap/zram
enabled and no extra prefetched layers.
- The BF16 checkpoint (113.6 GB for Qwen4-35B-A3B), plus up to ~170 GB of
  scratch.
- [uv](https://docs.astral.sh/uv/), and `transformers` from `main` (for
  `qwen4_moe`).

The scripts expect the checkpoint in `~/bcq/src` and scratch in `~/bcq/work`.
Change those with `--src` and `--work`. For Inkling-2-Mini, use
`code/bcq_inkling2.py` instead (its docstring lists the
`corpus → stats → alloc → gptq → pack` commands).

```sh
uv venv ~/bcq/.venv && bash install.sh   # torch cu128 + transformers main
P="$HOME/bcq/.venv/bin/python code/bcq_quant.py"

$P corpus --chat CHAT.txt --code CODE.txt --docs DOCS.txt  # calibration + eval rows
$P stats                                   # P1: routing heat per expert
$P sense --bs 2                            # P2: sensitivity per tensor class
$P --preset bcq-m alloc                    # P3: knapsack -> codec per expert
$P --preset bcq-m gptq                     # P4: GPTQ -> ~/bcq/work/q_alloc_bcq_m
```

`--preset` (before the subcommand) picks the `alloc`/`gptq` defaults from
[`code/recipes/presets.json`](code/recipes/presets.json); explicit flags still win:

| preset | experts | resident on BC-250 | use |
|---|---|---|---|
| `bcq-v4` (default) | 2.836 bpw | 12.43 GiB | best quality; contexts up to ~64K; Vulkan only |
| `bcq-m` | 2.836 bpw | 12.43 GiB | the v3 format: for older PreonStar versions and `--cuda` |
| `bcq-s` | 2.670 bpw (the v3.0 release recipe) | 11.81 GiB | long contexts (131K+), more free UMA |

`$P --preset bcq-s alloc` and `$P --preset bcq-s gptq` use the v3.0 settings
(v3.0 also used the `cal4a` calibration corpus). The byte targets assume the
bucketed head below; all presets share it.

`bcq-v4` has its own command: see [BCQ v4](#bcq-v4-new).

```sh
python code/bcq_pack.py --src ~/bcq/src --qdir ~/bcq/work/q_alloc_bcq_m \
  --stats ~/bcq/work/stats --out out/model --expert-scales u8 --pack-ple q4   # P6: pack
python code/bcq_decode.py verify-pack --bcq out/model --qdir ~/bcq/work/q_alloc_bcq_m
# bucketed head, from PreonStar gguf-tools/ (HOT.npy = the 72,700 hot vocab ids, perm[:72700] of a v3.0 head)
python gguf-tools/bcq_pack_head_bucket.py --src out/model --out out/model-hb \
  --mass MASS.npy --hot-mass 0.995 --extra-hot HOT.npy --clips 1.0,0.95,0.9,0.85,0.8,0.75,0.7
python code/bcq_pack_mtp.py --src ~/bcq/src --model-dir out/model     # optional MTP head
python code/bcq_pack_flashhead.py --model-dir out/model               # FlashHead clusters
```

**Before you run it:**

- **Fine-tunes (LoRA):** merge the adapter into the BF16 shards first, then
  quantize the merged directory:
  ```sh
  python code/merge_lora.py SRC_DIR ADAPTER OUT_DIR   # then --src OUT_DIR
  ```
  It merges PEFT-style `lora_A`/`lora_B` pairs in fp32 and casts back to the
  shard's dtype. The scale defaults to `alpha/rank` from the adapter metadata
  (`--scale` overrides it). Keys are renamed from `model.layers.` to
  `model.language_model.layers.` by default (`--prefix-from/--prefix-to`).
  Shards with no LoRA target are hard-linked, already-written shards are
  skipped so a rerun resumes, and it asserts at the end that every adapter
  target was matched.
- **`corpus` inputs:** `--chat` takes prompts in PreonStar's imatrix format
  (`gguf-tools/imatrix/dataset/rendered_prompts.txt`). `--code` and `--docs`
  take concatenated files split by `===== FILE ` lines. `corpus` also reads a
  tokenizer from `~/bcq/src/tokenizer-compat`, and downloads OpenR1-Math and
  Wikipedia samples from the HF Hub.
- **Optional:** `polish` (P5) fine-tunes the quantized experts against the BF16
  teacher. See `p5.sh`.
- **Exact command lines:** the v3.0 and BCQ-M runs are the presets above; the
  short-v3 runs used `alloc --bpw 2.67` with the then-default ladder. The shell scripts (`pipeline.sh`, `p4.sh`–`p6.sh`) are the
  first-pass commands, and were not updated for v3.

## Repository map

| path | what |
|---|---|
| `code/` | quantizer (`bcq_quant.py`, `bcq_inkling2.py`), codecs, packers, pure-NumPy decoder/verifier, `merge_lora.py`, eval6 evaluator |
| `code/recipes/` | per-architecture quantization recipes (`qwen4_moe.json`) |
| `code/merge_lora.py` | merge a PEFT LoRA into BF16 safetensors before quantizing |
| `pipeline_v4.sh`, `bench/own_answers/` | the default v4 recipe: own-answer text, calibration set, thinking test |
| `bench/` | P0 microbenchmarks behind the codec and layout choices: GEMV shader, rotation and sort tests, QSA churn, head bucketing |
| `receipts/` | raw evidence: KLD and allocation JSONs, logs from the quant runs, P9 parity/speed |
| [DECISIONS.md](DECISIONS.md) | plan, settled facts, memory budget, owner decisions |
| [RESULTS.md](RESULTS.md) | P0–P9 results and the post-P9 build ledger |
| [CONTRIBUTING.md](CONTRIBUTING.md) | how to change BCQ without breaking packs or inventing numbers |

**Provenance:**

- **Paths:** paths inside DECISIONS.md and RESULTS.md follow the PreonStar
  tree. `bcq/` and `gguf-tools/` became `code/` here, and `tests/bcq_bench/`
  became `bench/` and `receipts/runs/`.
- **Origin of the code:** it came from PreonStar `feat/bcq` @ `51649f8`. The
  copy that ran for the receipts differs in one line: there, `bcq_codecs.NF4`
  was not rounded to f16.

## Contributing

Issues and pull requests are welcome on
[GitHub](https://github.com/Trecto34/bcq-quant/issues). Read
[CONTRIBUTING.md](CONTRIBUTING.md) first: it covers the checks to run, the
format-compatibility rules, and what counts as evidence. For a bug, include the
command you ran and the log. For a new model, say which architecture and which
base checkpoint. The published packs and their cards are under
[Trecto on Hugging Face](https://huggingface.co/Trecto).

## License

BCQ is licensed under the [GNU AGPL v3.0](LICENSE) (`AGPL-3.0-only`) with one
additional term (section 7(b)): a fork, modified version or product that
contains BCQ must show "BCQ quant format and quantizer by Trecto" (or "by Adan
de Oliveira", or both names) with a link, in a visible place in its README.
[NOTICE](NOTICE) has the exact text.

If you publish a model quantized with BCQ, please credit it in a visible place on
the model card: "Quantized with BCQ by Trecto" (or "by Adan de Oliveira") with a
link to this repository.

Releases up to the license change were published under MIT and remain
available under it. To use BCQ under other terms, [open an
issue](https://github.com/Trecto34/bcq-quant/issues) to contact Trecto.
