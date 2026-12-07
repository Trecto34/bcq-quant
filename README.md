# BCQ: BC-250-native quant format

BCQ is a mixed-codec weight format built for the BC-250 (RADV GFX1013, 40 CUs) and the PreonStar (p36) Vulkan runtime. It is not a GGUF. It is meant for any model that fits on the BC-250. The model-specific parts are a recipe (`code/recipes/<arch>.json`) and the HF modeling code. **Qwen4-35B-A3B is the first model**, and every result below is for it. The quantizer runs one layer at a time on an RTX 3080 10 GB with 32 GB of RAM.

- **[DECISIONS.md](DECISIONS.md):** the plan, the settled facts, the memory budget and the owner decisions.
- **[RESULTS.md](RESULTS.md):** the P0–P9 results, including the shader microbenchmarks, codec choice, KLD, P8 head-to-head vs NanoPlus-V3, QSA long-context needles, and P9 MTP + FlashHead parity/speed.
- **`receipts/`:** the raw evidence. `runs/` has the KLD and allocation JSONs, `alloc/` has the allocation JSONs, `logs/` has the logs from the 3080 runs, and `p9/` has the P9 split-K/kv-only/Sage parity receipts.
- **Model artifact (HF):** [`Trecto/Qwen4-35B-A3B-BCQ`](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ) (`short-v3`, 11.97 GiB GPU weights + 259.6 MiB optional `mtp.safetensors` + FlashHead-clustered `head.safetensors` + 10.13 GiB host-mmap `ple_ngram.bin`).

## Codecs

| codec | bpw (incl. f16 scales) | used for |
|---|---|---|
| `q8r` | 8.125 | attention, shared expert, router, HC, indexer, PLE |
| `q6r` | 6.125 | GDN (GPTQ) |
| `nf4b` | 4.125 | hot experts |
| `pv25` | 2.625 | warm experts (2D pair-VQ, 32 entries) |
| `pv2` | 2.125 | cold experts (2D pair-VQ, 16 entries) |

The experts are rotated with WHT-32. A knapsack over routing importance (P3) sets the codec for each expert.

## Results: Qwen4-35B-A3B (v3, KLD vs BF16 top-64 on held-out text)

| build | expert bpw | KLD all | KLD non-chat | top-1 all / non-chat | resident |
|---|---|---|---|---|---|
| short (`allocshort_v2`, P4) | 2.67 | 0.203 | **0.118** | 0.869 / 0.892 | 11.98 GiB packed |
| 500K (`alloc500k_v2`, P4) | 2.27 | 0.283 | 0.177 | 0.841 / 0.866 | ~10.2 GiB |
| 500K + P5 polish | 2.27 | 0.278 | 0.176 | 0.844 / 0.867 | ~10.2 GiB |
| control: `nf4b` on all experts | 4.1 | 0.063 | | 0.939 | |

The targets were KLD ≤ 0.05 for the short build and ≤ 0.07 for the 500K build, and **neither build reaches its target yet**. Distillation on a rented GPU is the remaining lever (DECISIONS.md §6).

The P6 pack is verified bit-exact in pure NumPy (`code/bcq_decode.py`). In P8 head-to-head qualification on the BC-250 (`short-v3` vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` GGUF, NVMe), BCQ beat NanoPlus-V3 on WikiText-2 PPL (`6.9547` vs `7.4121`, -6.2%), `p36-eval hard-smoke` (`7/12` vs `5/12`), and decode speed (`93.4–95.3` vs `85.5–87.6 t/s`, up to `192K` allocation / `123K` needle PASS with QSA). In P9, optional MTP (`code/bcq_pack_mtp.py`) + FlashHead (`code/bcq_pack_flashhead.py`) + split-K QSA verify reaches `134.8–142.7 t/s` short-context decode and `117.2 t/s` at 24K (+28.2% over MTP-off). The P7–P9 Vulkan runtime and shaders are in [PreonStar](https://github.com/Trecto34/PreonStar) `main`.

## Running it (on the 3080 box)

```
install.sh                 # venv ~/bcq/.venv: torch cu128 + transformers main (qwen4_moe)
python code/bcq_quant.py corpus|stats|sense|alloc|gptq|polish ...
pipeline.sh                # P2 sense -> P3 alloc -> P4 GPTQ (first pass)
p4.sh p5.sh p6.sh          # later reruns (P4 500k, P5 polish, short P4 + distill)
python code/bcq_pack.py ...           # P6: pack into the BCQ container
python code/bcq_pack_mtp.py ...       # P9: pack optional MTP layer -> mtp.safetensors
python code/bcq_pack_flashhead.py ... # P9: reorder head.safetensors into 512 FlashHead clusters
python code/bcq_decode.py verify-pack|verify-forward ...
```

The defaults expect `~/bcq/src` (the HF BF16 weights) and `~/bcq/work`. The shell scripts are the commands from the first passes. The exact v3 command lines were not saved, and the logs start at layer 0. The v3 flags are the `bcq_quant.py` defaults with `--alloc alloc500k_v2|allocshort_v2 --bs 2`, and the outputs are tagged `-v3`.

`bench/` holds the P0 microbenchmarks that produced the codec and layout decisions: the GEMV shader `bcq_gemv.comp`, the rotation and down-projection sort tests, and QSA churn. File paths inside DECISIONS.md and RESULTS.md follow the PreonStar tree: `bcq/` and `gguf-tools/` became `code/` here, and `tests/bcq_bench/` became `bench/` and `receipts/runs/`.

The code comes from PreonStar `feat/bcq` @ `51649f8`. The copy that actually ran on the 3080 differs in one line only: there, `bcq_codecs.NF4` was not rounded to f16.

## License

MIT, same as PreonStar. See [LICENSE](LICENSE).
