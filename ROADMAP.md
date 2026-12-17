# BCQ Research Roadmap

## Artifact Folder Structure

```text
artifacts/bcq-roadmap/<run_id>/
├── ledger.jsonl
├── step-0.4/
├── step-0.5/
│   ├── PLAN.md                     # Free-space floor, temp/cache retention rules, abort thresholds
│   ├── OUTPUT.md                   # df/disk check before & after run, pruned bytes, remaining GiB
│   ├── DECISION.md                 # Explicit APPROVED or REJECTED status
│   └── disk_hygiene_report.json    # Free space before/after, large dirs, pruned/archived paths
└── step-1.1/
```

---

## Operating Protocol

### Practical Hygiene Habits for Quantization Runs

* **Pre-flight check before every step:** Check free space on the partition holding your model weights, calibration caches, and `artifacts/bcq-roadmap/` before starting any quantization, calibration sweep, or checkpoint save—and abort automatically if free space is tight.
* **Prune rejected/superseded artifacts early:** When a step ends in `REJECTED`, clear large intermediate tensors, temporary shards, or failed sweep dumps once `OUTPUT.md` and `DECISION.md` record the result, keeping only compact summaries/configs unless an artifact is needed for a direct follow-up.
* **Separate scratch from permanent artifacts:** Keep large intermediate caches/activations in a dedicated scratch path with explicit retention limits rather than letting unbounded temporary files accumulate alongside final model artifacts.

### Mandatory Step Gate Rules
1. **Before running a step:** Create `step-<X.Y>/PLAN.md` stating baseline commit/artifact IDs, exact parameters, runtime/VRAM budget, and quantitative **APPROVE** vs. **REJECT** gates.
2. **During execution:** Save raw outputs, metric dumps, and diff/config snapshots under `step-<X.Y>/`. Never overwrite prior step folders; if a step is **REJECT**ed, create a follow-up revision step (e.g., `step-1.2a/`) or record the exact rollback state.
3. **After execution:** Write `step-<X.Y>/OUTPUT.md` and `step-<X.Y>/DECISION.md` with an explicit `STATUS: APPROVED` or `STATUS: REJECTED` line, and append a record to `ledger.jsonl`.
4. **No silent passes:** A step with missing artifacts, unverified runtime/VRAM numbers, or metrics inside statistical noise must be marked **REJECTED** (or **INCONCLUSIVE / REJECTED** until re-run with higher sample/token budget).

---

## Reference Literature & Prior Context Links

### Core Research Papers (arXiv)
* **ApexQuant** (Data-Free Elastic Quantization / Prefill vs. Decode Compute): https://arxiv.org/abs/2610.07904
* **MXCode** (Vector Quantization for MX-Native Inference at Scale; $d=4, K=256$ vs. $d \ge 8$ LUT size & PreScale+ vs. PostScale): https://arxiv.org/abs/2611.00403
* **UniSVQ** (2-bit Unified Scalar-Vector Quantization): https://arxiv.org/abs/2606.10520
* **LC-QAT** (Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization): https://arxiv.org/abs/2606.10531
* **FragCal-DC / When Calibration Data Matter in Sub-4-Bit LM Quantization**: https://arxiv.org/abs/2611.11079
* **2-Bit "Trinity" / Beyond 4 bits: Data-Centric PTQ and Recovery** (including repetition penalty / "overthinking" loop findings & teacher-memory requirements): https://arxiv.org/abs/2610.28537
* **ProQuant** (Ultra-Low-Bit MoE Quantization & RoCo Routing-Consistent RMSNorm Finetune): https://arxiv.org/abs/2610.30779
* **CASA** (Beyond Scalar Sensitivity: Activation-Aware Mixed-Precision LLM Quantization with Cross-Layer Refinement): https://arxiv.org/abs/2609.25916
* **MIXQUANT** (Adaptive Mixed-Precision Quantization for LLMs): https://arxiv.org/abs/2607.23047
* **RotaryQuant** (Fused Compressed-Space Attention / KV-cache & IsoQuant throughput trade-offs): https://arxiv.org/abs/2609.05107 (verify exact arXiv ID in workspace/NotebookLM if needed)
* **OptR** (Output-Aware Rotation for INT2 KV-Cache Quantization): https://arxiv.org/abs/2608.02691
* **DRQ** (When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization): https://arxiv.org/abs/2610.11226
* **BARQ** (Balanced Codebook Refinement for Low-Bit LLM Quantization): https://arxiv.org/abs/2610.04490
* **BitsMoE** (Cost-Aware Bit Allocation in Spectral Space for MoE LLM Quantization): https://arxiv.org/abs/2606.00079
* **ThinQuant** (Scalable Rotation Learning for Weight and Activation Quantization of LLMs): https://arxiv.org/abs/2609.36120
* **Quantize with Confidence?** (Empirical Study of Quantization for Code Generation): https://arxiv.org/abs/2506.14266 (verify exact arXiv ID in workspace/NotebookLM if needed)
* **Leech Lattice Vector Quantization** (Spherical GPTQ / norm retraction): https://arxiv.org/abs/2402.10631

### Project Repositories & Notes
* `bcq-quant` repository: https://github.com/Trecto34/bcq-quant
* `PreonStar` (`p36`) repository: https://github.com/Trecto34/PreonStar
* Hugging Face model target: https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ
* Local notes: `2026-12-16 - BCQ-quant engine`, `2026-12-16 - BCQ-quant quantinization status`, `BCQ Quantization Plan`, `Model Quantization Status`, `Sub-12 GiB BCQ Quantization Plan`, `SUBQ analysis`.

---

## Stage 0 — Measurement, Reproducibility & Zero-Byte Inference Fixes

### TODO [ ] Step 0.1: Bootstrap Confidence Intervals & Expanded Token Budget in `eval6`
* **Refs:** `SUBQ analysis`, https://arxiv.org/abs/2611.11079, https://arxiv.org/abs/2610.28537
* **Objective:** Eliminate sub-noise false positives/negatives in `eval6` by adding paired bootstrap confidence intervals (CIs) and expanding evaluation token volume so decision gates exceed baseline noise (`>= 0.005` KL separation instead of `0.001` jitter).
* **Artifacts to Produce (`step-0.1/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `baseline_v4a_cal4a_u8_eval6.json` (assistant KL, non-chat KLD, WikiText-2 PPL, bootstrap 95% CIs)
  * Patch/diff reference for `tests/eval6/ci.py` (or equivalent harness script)
* **Approval Criteria (APPROVE):**
  * Paired bootstrap 95% CIs computed deterministically with fixed seed.
  * Baseline `v4a-cal4a-u8` reproduces baseline reference metrics (`~0.0619` eval6 assistant KL) and `95% CI` width is quantified.
* **Rejection Criteria (REJECT):**
  * Non-reproducible random seed, missing bootstrap intervals, or failure to run on existing baseline artifact.

### TODO [ ] Step 0.2: Add `pass@1` Coding/Tool Gate & Separate QA from Generation
* **Refs:** https://arxiv.org/abs/2610.28537, Quantize with Confidence?
* **Objective:** Add a deterministic `pass@1` coding and structured tool-call/decision benchmark suite, separating static QA from generative output so generation collapse is caught early.
* **Artifacts to Produce (`step-0.2/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `eval_suite_manifest.json` (task IDs, prompts, expected schemas/tests, seeds)
  * `baseline_pass1_report.json` (QA score vs. generation `pass@1` and loop/truncation rates)
* **Approval Criteria (APPROVE):**
  * Suite executes end-to-end with zero harness errors and reports separate QA vs. generation metrics plus `pass@1` and loop metrics.
* **Rejection Criteria (REJECT):**
  * Harness crashes, leaked grading answers in prompts, or merged QA/generation scores without breakdown.

### TODO [ ] Step 0.3: Test Inference-Time Repetition Penalty (`~1.3`) on Low-Bit Reasoning/Coding
* **Refs:** https://arxiv.org/abs/2610.28537
* **Objective:** Evaluate repetition penalty (`1.0` baseline vs. `1.2`, `1.3`, `1.4`) at zero weight/VRAM cost to measure reduction in degenerate repetition/"overthinking" loops and impact on reasoning/coding `pass@1`.
* **Artifacts to Produce (`step-0.3/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `rep_penalty_sweep.json` (per-setting `pass@1`, repetition rate, mean output length, latency)
* **Approval Criteria (APPROVE):**
  * Measurable reduction in repetition/loop failures without degrading `pass@1` or throughput beyond agreed tolerance.
* **Rejection Criteria (REJECT):**
  * Loop rate unchanged/worse or `pass@1` regresses outside bootstrap CI.

### TODO [ ] Step 0.4: End-to-End 40-Layer Validation (`vram_ok` + Async `Streams.save`)
* **Refs:** `2026-12-16 - BCQ-quant engine`, https://arxiv.org/abs/2610.07904
* **Objective:** Close the 40-layer end-to-end validation gap (`layers 0..39`) with `vram_ok` and async `Streams.save`, recording peak VRAM/UMA, wall-clock runtime, decode `t/s`, prefill `t/s`, and `eval6` + `pass@1` scores.
* **Artifacts to Produce (`step-0.4/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `e2e_40layer_telemetry.json` (peak GPU/UMA memory, layer timings, save time, decode/prefill `t/s`)
  * `e2e_40layer_eval.json`
* **Approval Criteria (APPROVE):**
  * All 40 layers complete without OOM or stream/save corruption, resident footprint stays `< 12.0 GiB`, and metrics match expected baseline behavior.
* **Rejection Criteria (REJECT):**
  * OOM, NaN/Inf tensors, corrupted saved weights, or unexplained quality/speed regression.

---

### TODO [ ] Step 0.5: SSD & Disk Hygiene Guardrail (Prevent Full-Disk Runs)
* **Refs:** `ROADMAP.md` Operating Protocol, prior SSD full-disk incidents
* **Objective:** Enforce a pre-flight free-space floor, quarantine/prune transient quantization caches and superseded experimental checkpoints, and verify available SSD headroom before and after every heavy run so the disk never hits 100%.
* **Artifacts to Produce (`step-0.5/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `disk_hygiene_report.json` (free GiB/percent before and after cleanup, top space consumers, pruned/moved paths, active target filesystem)
* **Approval Criteria (APPROVE):**
  * Target SSD/partition has sufficient free headroom above the pre-flight floor (e.g., at least `15–20%` free or a fixed minimum GiB buffer comfortably larger than the largest checkpoint/cache artifact for the upcoming step).
  * Stale/unapproved temporary caches, duplicate failed experiment dumps, and old logs are cleaned or moved off the hot partition, and `df -h` confirms headroom after execution.
* **Rejection Criteria (REJECT):**
  * Available disk space drops below the safety floor or hits near-full/read-only thresholds during a run, or required active/approved checkpoints are accidentally deleted without verification.

---

## Stage 1 — Zero-Shader Local PTQ, Allocation & Routing Upgrades (RTX 3080 10 GB)

### TODO [ ] Step 1.1: Prototype Qronos + Spherical GPTQ Norm Retraction in `bcq_quant.py`
* **Refs:** https://arxiv.org/abs/2402.10631, https://arxiv.org/abs/2610.28537, `bcq-quant`
* **Objective:** Implement Qronos-style discrepancy compensation and spherical norm retraction $\Pi_{\|w\|}(\tilde{w}) = \frac{\|w\|_2}{\|\tilde{w}\|_2}\tilde{w}$ inside a controlled `bcq_quant.py` experiment branch/flag while staying strictly within RTX 3080 10 GB VRAM.
* **Artifacts to Produce (`step-1.1/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `vram_profile_step1_1.json` (peak VRAM on RTX 3080; must stay safely `< 10 GB`)
  * `ab_step1_1_eval.json` vs. baseline (`eval6` KL + CI, WikiText-2 PPL, `pass@1`)
* **Approval Criteria (APPROVE):**
  * Runs within RTX 3080 VRAM budget with zero NaNs and beats baseline beyond the `eval6` CI/noise threshold without `pass@1` regression.
* **Rejection Criteria (REJECT):**
  * OOM on 10 GB RTX 3080, numerical instability, or no statistically supported improvement over baseline.

### TODO [ ] Step 1.2: Evaluate ThinQuant Subspace Rotations vs. Fixed WHT-32
* **Refs:** https://arxiv.org/abs/2609.36120
* **Objective:** Test ThinQuant subspace rotation learning on outlier activation directions (`~0.51 GiB` budget, short calibration runtime) against existing WHT-32 rotation handling.
* **Artifacts to Produce (`step-1.2/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `thinquant_timing_vram.json`
  * `ab_step1_2_eval.json` vs. Step 1.1 / baseline
* **Approval Criteria (APPROVE):**
  * Completes within calibration time and memory bounds and improves target error/KL or `pass@1` cleanly.
* **Rejection Criteria (REJECT):**
  * Calibration runtime/VRAM exceeds budget or quality does not improve over baseline.

### TODO [ ] Step 1.3: Upgrade P3 Bit Allocation with CASA Sensitivity + MIXQUANT Tail Regularization
* **Refs:** https://arxiv.org/abs/2609.25916, https://arxiv.org/abs/2607.23047
* **Objective:** Replace single-scalar sensitivity heuristics in P3 allocation with CASA-inspired Kronecker-factored sensitivity + MIXQUANT tail regularization while enforcing sub-12 GiB total resident size and per-layer high-bit safeguards.
* **Artifacts to Produce (`step-1.3/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `bit_allocation_summary.json` (per-layer / per-expert bit distribution, total GiB)
  * `ab_step1_3_eval.json`
* **Approval Criteria (APPROVE):**
  * Total resident model size remains `< 12.0 GiB` and improves `eval6` KL / `pass@1` over previous step without creating severe tail-expert collapse.
* **Rejection Criteria (REJECT):**
  * Exceeds 12 GiB target or degrades `pass@1` / held-out perplexity.

### TODO [ ] Step 1.4: A/B Test GEMQ Router Tuning vs. ProQuant RoCo (RMSNorm-Only)
* **Refs:** https://arxiv.org/abs/2610.30779
* **Objective:** Run a controlled A/B comparison between (a) router-focused fine-tuning (`GEMQ`-style) and (b) `RoCo` (Routing-Consistent RMSNorm Finetune) on top of the best Stage 1 candidate, explicitly avoiding unregularized calibration-only overfitting (`DRQ`, https://arxiv.org/abs/2610.11226).
* **Artifacts to Produce (`step-1.4/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `router_drift_metrics.json` (routing agreement vs. reference, `eval6` KL, held-out PPL, `pass@1`)
* **Approval Criteria (APPROVE):**
  * Winner improves routing stability and `eval6` / `pass@1` on both in-distribution and held-out evaluations.
* **Rejection Criteria (REJECT):**
  * Improves calibration/routing metrics only while hurting held-out perplexity or `pass@1`.

### TODO [ ] Step 1.5: RCO-Inspired `down_proj` vs. `gate_up` Bit Asymmetry Audit (Fast-Fail)
* **Refs:** ISTA-DASLab RCO (llama.cpp tensor allocation recipes, `tensor-allocation/*.rco-allocation.txt`), https://arxiv.org/abs/2610.28537
* **Hypothesis:** ISTA-DASLab's task-loss RCO allocations (`Q2_K_XL`, `Q3_K_XXS`, `Q3_K`) consistently assign higher precision to `down_proj` than `gate`/`up` across layers. If `alloc_v4a_cal4a_u8` under-allocates `down_proj` relative to `gate_up`, shifting bits at iso-size (`<12.0 GiB` resident, zero shader change) may recover assistant KL without the tail-floor penalty seen in Step 1.3.
* **Artifacts to Produce (`step-1.5/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `rco_bit_asymmetry.json` (per-layer `down` vs. `gate_up` bpw for `alloc_v4a_cal4a_u8` vs. the published RCO curves, plus the early-exit verdict)
  * `ab_step1_5_eval.json` (only if the pre-screen passes: `eval6` KL + CI, WikiText-2 PPL)
* **Pre-screen (CPU-only, ~15 min):** Inspect per-layer `down` vs. `gate_up` bpw in `alloc_v4a_cal4a_u8` against the published RCO allocation curves. **Early-exit / skip the GPU run** if `v4a-cal4a-u8` already allocates meaningfully more bits to `down` than `gate_up` across deep layers.
* **Gate:** If under-allocated, run one bounded `down`-weighted P3 allocation (`<12.0 GiB`) -> full 40-layer GPTQ + `eval6` + `tests/eval6/ci.py` against `0.061921` (`|Δ| >= 0.005`, 95% CI excludes 0). Prune the candidate qdir immediately if rejected.
* **Approval Criteria (APPROVE):**
  * Pre-screen finds `down` under-allocated, and the rebalanced candidate beats baseline assistant KL beyond the gate (`|Δ| >= 0.005`, paired 95% CI excludes 0, correct direction) at `<12.0 GiB` resident with `pass@1` not regressing.
* **Rejection Criteria (REJECT):**
  * Pre-screen early-exits (`down` already >= `gate_up` across deep layers), or the candidate fails the `eval6` gate, or `pass@1` regresses. Record rollback to baseline.

---

## Stage 2 — Coupled Calibration & Codebook/Scale Recovery

### TODO [ ] Step 2.1: Build Diverse Calibration Set (Including Portuguese / Non-English & Coding)
* **Refs:** https://arxiv.org/abs/2611.11079, https://arxiv.org/abs/2610.28537
* **Objective:** Assemble a balanced calibration/recovery corpus including English, Portuguese, and code/tool prompts so sub-4-bit behavior does not over-index on a single language or domain.
* **Artifacts to Produce (`step-2.1/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `calibration_corpus_stats.json` (token counts per language/domain, deduplication & contamination checks)
* **Approval Criteria (APPROVE):**
  * Corpus stats verified, balanced across target domains/languages, and clean of evaluation leakage.
* **Rejection Criteria (REJECT):**
  * Test/eval prompt leakage or severe domain skew/corruption.

### TODO [ ] Step 2.2: Execute Memory-Safe Codebook/Scale Recovery (RFT) with BARQ Balancing
* **Refs:** https://arxiv.org/abs/2610.28537, https://arxiv.org/abs/2610.04490
* **Objective:** Run targeted recovery fine-tuning on codebook entries/scales/norms (avoiding full-model BF16 teacher OOM on 10 GB VRAM via block-wise execution, compact/quantized teacher distillation, or approved remote compute) with BARQ-style balanced usage so codewords do not go dead.
* **Artifacts to Produce (`step-2.2/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `rft_training_log.json` (loss curve, codebook utilization/entropy, peak memory)
  * `ab_step2_2_eval.json` (held-out PPL, `eval6` KL, `pass@1`, repetition rate)
* **GSQ-Style Joint Grid & Scale Recovery (inside RFT + BARQ):** Extend `cmd_polish` recovery beyond scale-only / norm tuning to test GSQ-style joint grid-assignment + `u8` scale optimization (Gumbel-Softmax / STE relaxation over the existing `pv2`/`pv25`/`pv3`/`nf4b` codebooks, keeping trunk/attention/shared-expert precision intact). Target: capture the gradient-recovery gap demonstrated by `GSQ-RCO` while staying inside the zero-shader BCQ v3.0 format (`<12.0 GiB` resident on BC-250).
* **Approval Criteria (APPROVE):**
  * Held-out perplexity, `eval6` KL, and `pass@1` all improve over Stage 1 without codebook collapse or memory violation.
* **Rejection Criteria (REJECT):**
  * Held-out generalization regresses (`DRQ` failure mode) or codebook utilization collapses.

---

## Stage 3 — RDNA 2 / PreonStar Format & Kernel Co-Design

### TODO [ ] Step 3.1: Prototype Candidate Low-Bit Formats in Python (`MXCode d=4, K=256`, `UniSVQ` / `LC-QAT`, `BitsMoE`)
* **Refs:** https://arxiv.org/abs/2611.00403, https://arxiv.org/abs/2606.10520, https://arxiv.org/abs/2606.10531, https://arxiv.org/abs/2606.00079
* **Objective:** Prototype and measure SQNR vs. BPE vs. LUT/metadata size on 1–3 representative layers in Python for:
  1. `d=4, K=256` VQ (`<= 1 KB` LUT target, comparing `PostScale` vs. `u8` `PreScale+`),
  2. Affine/linear-constrained reconstruction (`UniSVQ` / `LC-QAT`), and
  3. Shared-basis spectral decomposition (`BitsMoE`).
* **Artifacts to Produce (`step-3.1/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `format_prototype_benchmark.csv` & `.json` (SQNR, effective BPE, LUT/table bytes, reconstruction error)
* **Approval Criteria (APPROVE):**
  * At least one candidate achieves clear SQNR/BPE gains within `< 12 GiB` projected model size and small LUT/table footprint.
* **Rejection Criteria (REJECT):**
  * LUT/metadata overhead or reconstruction error fails to beat current baseline projections.

### TODO [ ] Step 3.2: Benchmark RDNA 2 / PreonStar Shader & Memory Trade-Offs on 1–3 Layers
* **Refs:** `PreonStar`, https://arxiv.org/abs/2610.07904, https://arxiv.org/abs/2608.02691
* **Objective:** Implement the winning format prototype in PreonStar (`p36`) on 1–3 layers first and measure decode `t/s`, prefill `t/s`, LDS/register usage, and numerical parity against the Python reference decoder. (For long-context KV compression if needed, benchmark `OptR` vs. alternatives rather than high-overhead schemes.)
* **Artifacts to Produce (`step-3.2/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `rdna2_layer_benchmark.json` (decode `t/s`, prefill `t/s`, shader/LDS/register stats, max numerical diff vs. reference)
* **Approval Criteria (APPROVE):**
  * Matches Python reference decoder numerically and meets decode/prefill speed targets without LDS/register stalls.
* **Rejection Criteria (REJECT):**
  * Numerical mismatch with reference decoder or unacceptable decode/prefill slowdown.

### TODO [ ] Step 3.3: Full 40-Layer Release Candidate & Final Sign-Off
* **Refs:** https://github.com/Trecto34/bcq-quant, https://github.com/Trecto34/PreonStar, https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ
* **Objective:** Roll out the approved format and allocator across all 40 layers, run the complete `eval6` + `pass@1` + throughput/memory suite, and decide whether to promote to release or roll back to the last approved checkpoint.
* **Artifacts to Produce (`step-3.3/`):**
  * `PLAN.md`, `OUTPUT.md`, `DECISION.md`
  * `final_40layer_report.json` (resident GiB, decode/prefill `t/s`, `eval6` KL + CI, WikiText-2 PPL, `pass@1`, loop rate)
* **Approval Criteria (APPROVE):**
  * Resident size `< 12.0 GiB`, all safety/quality/speed gates pass, and `DECISION.md` records `STATUS: APPROVED` with exact artifact hashes.
* **Rejection Criteria (REJECT):**
  * Any hard gate fails; agent records `STATUS: REJECTED` and points to the last `APPROVED` checkpoint.

---

## Agent Step Template (`PLAN.md` / `OUTPUT.md` / `DECISION.md`)

Use this exact structure inside each `step-<X.Y>/` folder:

```markdown
# Step <X.Y> — <Title>

## PLAN
- Baseline Commit / Artifact: <git sha or run_id/step>
- Target Footprint & Hardware Constraints: <e.g., <12.0 GiB UMA, RTX 3080 10 GB VRAM>
- Exact Command / Config: <command or config path>
- APPROVE Gate: <explicit numeric/behavioral criteria>
- REJECT Gate: <explicit failure criteria>

## OUTPUT
- Observed Metrics: <exact numbers with CIs / units>
- Generated Artifacts: <file paths in step folder>
- Anomalies / Notes: <any warnings, retries, or environment notes>

## DECISION
- STATUS: APPROVED | REJECTED
- Rationale: <factual summary tied to metrics and artifacts>
- Next Step: <step-<next> or remediation step-<X.Ya>>
```

```
