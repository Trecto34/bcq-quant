# BCQ: a quant format built for the AMD BC-250

BCQ is a mixed-codec weight format for the AMD BC-250 (gfx1013, 16 GB shared
GDDR6). It runs on the [PreonStar](https://github.com/Trecto34/PreonStar)
Vulkan engine. This repo holds the quantizer, the design decisions and the raw
receipts behind every number below.

It is **not a GGUF**, and nothing but PreonStar loads it. The first model is
**Qwen4-35B-A3B**: 11.97 GiB on the GPU, 93–103 t/s decode (135–143 t/s with
MTP) on one BC-250.

## Run the pre-quantized model

You don't need this repo for that. Get the engine and the weights:

```sh
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar && make
hf download Trecto/Qwen4-35B-A3B-BCQ --local-dir models/Qwen4-35B-A3B-BCQ
./p36-server --vulkan -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 --port 8000
```

Board setup (Mesa/RADV, governor, UMA split) is in PreonStar's
[`docs/hardware/bc250.md`](https://github.com/Trecto34/PreonStar/blob/main/docs/hardware/bc250.md).

## What's in a BCQ model

Each MoE expert gets a codec based on how often the router picks it. The
trunk layers that hurt most when quantized stay at high precision.

| codec | bpw (incl. f16 scales) | used for |
|---|---|---|
| `q8r` | 8.125 | attention, shared expert, router, hyper-connections, indexer, PLE projections |
| `q6r` | 6.125 | GatedDeltaNet |
| `nf4b` | 4.125 | hot experts |
| `pv25` | 2.625 | warm experts (2D pair-VQ, 32-entry codebook) |
| `pv2` | 2.125 | cold experts (2D pair-VQ, 16-entry codebook) |

- **Expert pipeline:** experts are Walsh-Hadamard rotated (WHT-32) and
  GPTQ-calibrated. A knapsack spends the bit budget where it lowers KL
  divergence most. Routed experts average 2.67 bpw.
- **Fast decode:** pair-VQ decodes straight into `f16vec2`. Weights are stored
  in the wave-coalesced XCOAL layout, which suits the BC-250's packed-FP16 path.
- **Files:** the model is a directory (`manifest.json` + `.bin` payloads), plus
  a 10.13 GiB Q4 per-layer n-gram embedding table (`ple_ngram.bin`) that is
  `mmap`'d from disk, not held on the GPU.
- **Optional extras:** an MTP draft head (`mtp.safetensors`, 260 MiB) and a
  FlashHead-clustered output head.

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

Full ledger: [RESULTS.md](RESULTS.md).

## Limits

- **It is lossy.** The KLD target was ≤ 0.05, and short-v3 is at 0.203
  overall. Code, reasoning and docs track BF16 closely (KLD 0.055–0.075). Chat
  and multilingual text lose the most. The next lever is distillation on a
  rented GPU ([DECISIONS.md](DECISIONS.md) §5.1).
- **The quantizer only supports Qwen4-35B-A3B today.** The format is
  model-agnostic: per-model rules live in a recipe (`code/recipes/<arch>.json`).
  But `bcq_quant.py` still hardcodes Qwen4's expert shapes, and
  `bcq_pack_mtp.py` its shard layout. A new model needs a recipe and small code
  changes.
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
Change those with `--src` and `--work`.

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
| `code/` | quantizer (`bcq_quant.py`), codecs, packers, pure-NumPy decoder/verifier |
| `bench/` | P0 microbenchmarks behind the codec and layout choices: GEMV shader, rotation and sort tests, QSA churn |
| `receipts/` | raw evidence: KLD and allocation JSONs, logs from the quant runs, P9 parity/speed |
| [DECISIONS.md](DECISIONS.md) | plan, settled facts, memory budget, owner decisions |
| [RESULTS.md](RESULTS.md) | P0–P9 results |

**Provenance:**

- **Paths:** paths inside DECISIONS.md and RESULTS.md follow the PreonStar
  tree. `bcq/` and `gguf-tools/` became `code/` here, and `tests/bcq_bench/`
  became `bench/` and `receipts/runs/`.
- **Origin of the code:** it came from PreonStar `feat/bcq` @ `51649f8`. The
  copy that ran for the receipts differs in one line: there, `bcq_codecs.NF4`
  was not rounded to f16.

## License

MIT, same as PreonStar. See [LICENSE](LICENSE).
