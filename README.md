# BCQ: a quant format built for the AMD BC-250

BCQ is a mixed-codec weight format for the AMD BC-250 (gfx1013, 16 GB shared
GDDR6). It runs on the [PreonStar](https://github.com/Trecto34/PreonStar)
Vulkan engine. This repo holds the quantizer, the design decisions and the raw
receipts behind every number below.

It is **not a GGUF**, and nothing but PreonStar loads it. Packs exist for
**Qwen4-35B-A3B** and its fine-tunes, and for **Inkling-2-Mini**; the Qwen4 base
pack is 11.81 GiB on the GPU, 94 t/s decode (144 t/s with MTP) on one BC-250.

## Models

Published BCQ packs, all runnable in PreonStar:

| pack | base model |
|---|---|
| [Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ) | Qwen/Qwen4-35B-A3B (the reference pack) |
| [Qwen4-35B-A3B-abliterated-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-abliterated-BCQ) | orcarouter/Qwen4-35B-A3B-abliterated |
| [Qwen4-35B-A3B-Unbound-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Unbound-BCQ) | nokeepai/Qwen4-35B-A3B-Unbound |
| [Swift-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Swift-Qwen4-35B-A3B-BCQ) | ukisai/Swift-Qwen4-35B-A3B |
| [ThinkingCap-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ) | bottlecapai/ThinkingCap-Qwen4-35B-A3B |
| [Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ) | banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF |
| [Inkling-2-Mini-BCQ](https://huggingface.co/Trecto/Inkling-2-Mini-BCQ) | thinkingmachines/Inkling-2-Mini + Adaptive-Harmonic sidecar |

## Run the pre-quantized model

You don't need this repo for that. Get the engine and the weights (this example uses the base Qwen4 pack; any pack above runs the same way):

```sh
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar && make
hf download Trecto/Qwen4-35B-A3B-BCQ --local-dir models/Qwen4-35B-A3B-BCQ
./p36-server --vulkan -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 --port 8000
```

Board setup (Mesa/RADV, governor, UMA split) is in PreonStar's
[`docs/hardware/bc250.md`](https://github.com/Trecto34/PreonStar/blob/main/docs/hardware/bc250.md).
The Qwen4 v3.0 packs need PreonStar tag `bcq-v3.0` (`4882b3d`) or newer; older binaries refuse the bucketed head instead of running it wrongly. The Inkling-2-Mini pack needs `022569d` or newer.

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

- An NVIDIA GPU with ≥ 10 GB (an RTX 3080 10 GB was used) and 32 GB of RAM.
  The quantizer works one layer at a time.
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
$P alloc --bpw 2.67 --name allocshort_v2   # P3: knapsack -> codec per expert
$P gptq --alloc allocshort_v2 --bs 2       # P4: GPTQ -> ~/bcq/work/q_allocshort_v2

python code/bcq_pack.py --src ~/bcq/src --qdir ~/bcq/work/q_allocshort_v2 \
  --stats ~/bcq/work/stats --out out/model --pack-ple q4   # P6: pack
python code/bcq_decode.py verify-pack --bcq out/model --qdir ~/bcq/work/q_allocshort_v2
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
- **Exact command lines:** the v3 runs used the `bcq_quant.py` defaults shown
  above. The shell scripts (`pipeline.sh`, `p4.sh`–`p6.sh`) are the
  first-pass commands, and were not updated for v3.

## Repository map

| path | what |
|---|---|
| `code/` | quantizer (`bcq_quant.py`, `bcq_inkling2.py`), codecs, packers, pure-NumPy decoder/verifier, `merge_lora.py`, eval6 evaluator |
| `code/recipes/` | per-architecture quantization recipes (`qwen4_moe.json`) |
| `code/merge_lora.py` | merge a PEFT LoRA into BF16 safetensors before quantizing |
| `bench/` | P0 microbenchmarks behind the codec and layout choices: GEMV shader, rotation and sort tests, QSA churn, head bucketing |
| `receipts/` | raw evidence: KLD and allocation JSONs, logs from the quant runs, P9 parity/speed |
| [DECISIONS.md](DECISIONS.md) | plan, settled facts, memory budget, owner decisions |
| [RESULTS.md](RESULTS.md) | P0–P9 results and the post-P9 build ledger |

**Provenance:**

- **Paths:** paths inside DECISIONS.md and RESULTS.md follow the PreonStar
  tree. `bcq/` and `gguf-tools/` became `code/` here, and `tests/bcq_bench/`
  became `bench/` and `receipts/runs/`.
- **Origin of the code:** it came from PreonStar `feat/bcq` @ `51649f8`. The
  copy that ran for the receipts differs in one line: there, `bcq_codecs.NF4`
  was not rounded to f16.

## License

MIT, same as PreonStar. See [LICENSE](LICENSE).
