# Contributing to BCQ

BCQ is a weight format, a quantizer and a packer. A change can easily make a
model that loads but decodes garbage, or a number in the docs that no run ever
produced. This guide is about avoiding both.

It covers humans and AI agents. The rules are the same; the agent section at the
end is about the failure modes agents have here.

## What belongs in this repo

| Change | Where |
|---|---|
| Codec math, GPTQ, allocation, rotation, XCOAL layout | `code/` |
| Container format, packing, MTP/FlashHead packers | `code/bcq_pack*.py` |
| Pure-NumPy decoder and verifier | `code/bcq_decode.py` |
| Codec/layout microbenchmarks | `bench/` |
| Raw evidence for a number (KLD JSON, logs, parity) | `receipts/` |
| Plan, settled facts, decisions | `DECISIONS.md` |
| Measured results ledger | `RESULTS.md` |
| Runtime kernels, Vulkan shaders, `p36` CLI | [PreonStar](https://github.com/Trecto34/PreonStar), not here |
| Published model weights and their cards | `~/bcq-models/<pack>/README.md`, then the HF repo |

If a change needs both a pack-format change here and a loader/kernel change in
PreonStar, say so in the PR and link both. The format is the contract between
the two repos.

## Read before you touch anything

1. `README.md` for the current model lineup, codec table and commands.
2. `DECISIONS.md` for why the format looks like this. It is a decision log,
   not a tutorial.
3. `RESULTS.md` for the measured numbers and the P0–P9 phases.
4. The docstring at the top of the file you are editing. `bcq_quant.py`,
   `bcq_pack.py`, `bcq_codecs.py` and `bcq_decode.py` each document their own
   conventions.

The docs are a snapshot of past runs. The code is what runs today. When they
disagree, do not silently pick one: report the discrepancy, and fix the doc in
the same PR if you are sure which side is current.

## Ground rules

These apply to every contribution, including doc-only ones.

1. **No number without a source.** Every figure in a README, card, commit
   message or PR description must come from a receipt in `receipts/`, a log you
   can point at, or a command you ran and pasted. If you did not measure it,
   write "not measured" or leave it out.
2. **Append to the ledger, don't rewrite it.** `RESULTS.md` and `DECISIONS.md`
   record what happened on a date. Add a dated section for new work. To correct
   an old entry, keep the old text and say what was wrong ("corrected: ..."),
   the way `RESULTS.md` does for the P5 polish that made KLD worse.
3. **The format is a contract.** Anything written into `bcq.json`, an
   `expert_table` or a packed blob is read by a runtime that may be older than
   your change. Never renumber an existing codec id, never reinterpret an
   existing field. Add a new id or bump `format_version` instead, and make the
   runtime refuse unknown values rather than misread them.
4. **Receipts are evidence.** Never delete, edit or regenerate a log or JSON in
   `receipts/` to make a number prettier. New evidence goes next to the old.
5. **No weights or checkpoints in git.** This repo holds code, docs and small
   receipts. Multi-GB model files live in `~/bcq-models` and on Hugging Face.
   Keep `__pycache__`, `*.pt`, `*.bin` and scratch files out of commits.
6. **Don't touch work you didn't create.** Untracked files in the tree may be
   someone's in-progress work. Read before overwriting or deleting.

## Environment

The quantizer needs CUDA: `code/bcq_quant.py` loads the model with
`dev='cuda'` and there is no CPU device flag. It was built for an RTX 3080
10 GB with 32 GB of RAM, one decoder layer on the GPU at a time.

Packing, verification and the codec self-tests run on the CPU. That is how the
BC-250 does P6.

```sh
uv venv ~/bcq/.venv && bash install.sh   # torch cu128, transformers main, accelerate, pyarrow
source ~/bcq/.venv/bin/activate
```

`install.sh` pulls `transformers` from `main` because `qwen4_moe` is what
provides the model code. The scripts also expect the BF16 checkpoint in
`~/bcq/src` and scratch in `~/bcq/work` (`--src` and `--work` override those).

There is no `pyproject.toml`, no test runner and no CI. The checks below are
scripts you run yourself.

## Layout and conventions you must preserve

These are load-bearing; changing one changes every existing file.

- **Codec ids** (`codec_id` in `bcq.json`, also in `expert_table`): `pv2=2`,
  `pv25=3`, `pv3=4`, `nf4b=6`, `q6r=7`, `q8r=8`. Id 5 is not assigned. The same
  table is in `bcq_pack.py` and `bcq_pack_mtp.py` (`bcq_decode.py` is missing
  `pv3`; see *Known gaps*).
- **`expert_table`**: `U32[E, 8]` per layer. Entry 0 is the gate/up codec id,
  entry 4 the down codec id, OR'd with `0x100` when the expert's group scales are
  u8 (`bcq_pack.py`).
- **Expert order**: experts are sorted hot → cold by P1 routing mass, and the
  router rows (`mlp.gate.weight`) are permuted to match. Anything that reads
  `expert_table` assumes that order.
- **XCOAL layout**: codes are packed so adjacent lanes read adjacent x groups.
  `LPR = gcd(32, K // WPL)` (`bcq_codecs.xcoal_groups`), so non-power-of-two K
  (2304, 1152) still packs. The scale group stays "128 weights of the row" in
  that order.
- **Scale groups**: 128 weights. fp16 mode stores one f16 scale per group. u8
  mode (V5-2A) stores one f16 super-scale per row plus one u8 per group,
  `scale_g = q_g * s_row`, with `s_row = 0` meaning the whole row decodes to
  zero.
- **Pair-VQ**: pairs are adjacent k `(2i, 2i+1)`, matching the GEMV's
  `f16vec2`. `pv25` and `pv3` carry extra index planes after the base words.
- **Norms**: `Qwen4MoeTextRMSNorm` is stored as `1 + w`; the gated norm
  (`linear_attn.norm`) stays plain `w`. `config.json` keeps HF's raw convention.
- **Head bucket**: hot `lm_head` rows stay `q8r` in ascending token order, cold
  rows go to `nf4b`, and `lm_head_perm` maps stored rows back to token ids.

## The pipeline, and what each step leaves behind

All commands assume `~/bcq/src` holds the BF16 checkpoint.

```sh
P="$HOME/bcq/.venv/bin/python code/bcq_quant.py"

$P corpus --chat CHAT.txt --code CODE.txt --docs DOCS.txt   # ~/bcq/work/corpus.pt
$P stats                                    # stats/ + ref_top64
$P sense --bs 2                             # ~/bcq/work/sense.json -> code/recipes/<arch>.json (once per arch)
$P alloc --bpw 2.67 --name <name>            # ~/bcq/work/<name>.json
$P gptq --alloc <name> --bs 2                # ~/bcq/work/q_<name>/, final KLD line
$P polish --alloc <name> --bs 2              # optional, q_<name>_polish
```

Then pack and verify:

```sh
python code/bcq_pack.py --src ~/bcq/src --qdir ~/bcq/work/q_<name> \
  --stats ~/bcq/work/stats --out out/model [--pack-ple q4]
python code/bcq_decode.py verify-pack --bcq out/model --qdir ~/bcq/work/q_<name>
python code/bcq_decode.py verify-forward --bcq out/model --qdir ~/bcq/work/q_<name> --src ~/bcq/src
python code/bcq_pack_mtp.py --src ~/bcq/src --model-dir out/model      # optional
python code/bcq_pack_flashhead.py --model-dir out/model                # optional
```

`code/bcq_inkling2.py` is the separate end-to-end pipeline for Inkling-2-Mini
(`corpus → stats → alloc → gptq → pack`). Its docstring is the usage reference.

## Checks

Run the cheapest check that can catch your mistake, and paste its output in the
PR. None of these are wired into CI.

| You changed | Run |
|---|---|
| A codec, XCOAL grouping, GPTQ or u8 scales | `python code/bcq_codecs.py` (self-tests: round-trip, group sizes for K 512/2048/4096/1536, GPTQ beats RTN, u8 scale grid) |
| The layer-major loop or model loading | `python code/test_lm.py` (2 layers vs HF forward, needs the checkpoint) |
| Batching or stream handling | `python code/test_batch.py [N]`, `python code/test_batch32.py` (row independence) |
| Packing or container fields | `python code/bcq_pack.py` on a small slice, then `verify-pack` and `verify-forward` |
| Quantizer math | `$P gptq --layers 0:1 --bs 1` smoke, then the KLD line at the end of a real run |
| Docs or a model card | Cross-check every number against `receipts/` or the card it came from |
| A new codec tier | the sweep script in `bench/codec_sweep.py` on held-out layers, and update the RATIO table only with the measured numbers |

The pure-NumPy path is the oracle. `DECISIONS.md` P6 states the rule: debug with
a NumPy recompute from the container before touching kernels. If `verify-pack`
disagrees with your packer, the packer is wrong until proven otherwise.

### Known gaps in the verifier

Verified in this tree, worth knowing before you trust a green check:

- `code/bcq_decode.py` has no `pv3` (id 4) in `ID_TO_CODEC`, so `verify-pack`
  cannot decode expert matrices packed as `pv3` even though `bcq_pack.py` can
  write them.
- `bcq_decode.py` computes `LPR = min(32, nl)` while `bcq_codecs.py` and
  `bcq_pack.py` use `LPR = gcd(32, K // WPL)`. For Qwen4's K (2048, 512) they
  agree. For non-power-of-two K (Inkling-2's 2304, 1152) they do not, so treat
  `verify-pack` as Qwen4-only until the two are aligned.
- `bcq_quant.py` is CUDA-only, and the 10 GB / 32 GB configuration is the one
  that was tested. Smaller cards are plausible but unmeasured.

If your change closes one of these, say so in the PR. If you hit a new one, add
it here instead of working around it silently.

## Compatibility checklist for a format change

A change to the container or packing is done only when all of these hold:

- [ ] Old files still load, or the loader refuses them with a clear error.
- [ ] The same data reads back bit-exactly through the pure-NumPy decoder.
- [ ] Codec ids and `expert_table` semantics are unchanged, or a new id/flag
      was added without reusing an old number.
- [ ] `format_version` was bumped if the meaning of an existing field changed.
- [ ] The PreonStar loader change is written, linked, and tested against a pack
      from this repo.
- [ ] A pack produced before the change still passes `verify-forward`.

## Commits and pull requests

Commit subjects in this repo follow `area: what changed`, for example
`codecs: u8 scales decode underflowed rows to 0 instead of NaN`,
`pack: --expert-scales u8 and --ple-manifest (V5-2A runtime)` or
`docs: current model lineup, pv3/u8/bucketed head, post-P9 ledger`. Keep one
logical change per commit.

A PR should say:

- **What changed and why**, in one paragraph a reader can follow without the diff.
- **Evidence**: the commands you ran and their real output, or the receipt file
  you added.
- **What you did not verify**, and why (no GPU, no checkpoint, no runtime build).
  An unverified claim becomes a bug report later.
- **Compatibility**: does an existing pack still load? Does the runtime need a
  matching change?

Do not squash unrelated cleanup into a format change. Do not reformat whole
files to match your editor.

## Model cards for new packs

A pack is not done when it runs. It is done when its card exists and is true.

- The working copy lives at `~/bcq-models/<pack>/README.md`; the published copy
  is the HF repo with the same content. Publish with
  `hf upload <user>/<repo> README.md README.md`.
- Start from an existing card of the same family (Qwen4 v3.0 packs share a
  structure) and keep the front matter: `license`, `base_model`,
  `base_model_relation: quantized`, `tags`, `language`.
- State the runtime requirement with a PreonStar commit or tag.
- Separate the evaluators. Torch (`bcq_eval6.py`, no runtime KV quantization)
  and the `p36` runtime (with KV quantization) give different absolute KL. Say
  which one each table used.
- Every number comes from that pack's own run against its own BF16 teacher.
  Never copy a fine-tune's table from the base pack.
- Say what did not change (PLE table, `lm_head`, `embed_tokens`, MTP head) and
  how you know: the tensor diff, not a guess.
- Record the build id in the title and the `How it was built` section.

## Working with AI agents

Agents are welcome here. The failure mode is confident invention, so:

- **Read the file before you claim what it does.** `grep` for the constant, open
  the function. Do not describe code from memory of a similar project.
- **Run the check, or say you didn't.** Never write a plausible audit score,
  KLD, t/s or `peak ... GiB` line that no command produced. If the environment
  cannot run it (no GPU, no checkpoint, no SSH), write that down.
- **Numbers come from receipts, never from prose.** If a value appears only in
  a README, find the run behind it before repeating it in a new table.
- **When docs and code disagree, report both.** Do not "harmonize" them by
  choosing the nicer one.
- **Keep the diff minimal and in the surrounding style.** Do not rename, reformat
  or delete things to make the change look cleaner.
- **Don't stage what you didn't author.** Untracked WIP files and `__pycache__`
  are not yours to commit.
- **State your uncertainty in the final message.** A short "not verified: X"
  is worth more than a confident paragraph.

## Reporting a bug

Include the commit, the exact command, the model directory and pack revision,
the GPU/board, and the full log or the `peak ... GiB` line. If a number looks
wrong, attach the receipt and the command that produced it.

## License

BCQ is released under the GNU AGPL v3.0 only, with the attribution term in
`NOTICE` (see `LICENSE`). By submitting a pull request you agree that:

- your contribution is licensed under the same terms,
- you have the right to submit it, and
- the maintainer (Trecto) may also license it under other terms, for example
  when granting a project permission to use BCQ outside the AGPL.
