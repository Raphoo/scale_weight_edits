# scale_weight_edits

**Which models can rewrite which other models' weights?**

This repo runs a large cross-model grid of *weight-space editing* sessions. One
model (the **editor**) is given direct, gradient-free access to the weights of
another model (the **target**) and asked to change its behaviour. We do this
for every (editor, target) pair across a size ladder, for seven editing goals,
and plot the result as heatmaps.

It extends **"Language Models Can Rewrite Their Own Weights"**, Fan, He, Yang,
Mao, Zhu, Cheng, Liang, Shen, Li, Guo & Liu, [arXiv:2611.21885](https://arxiv.org/abs/2611.21885)
(v2, 18 Nov 2026).

---

## What the original paper did, and what this adds

The paper puts a frozen LLM in a persistent Python session with its own weights
in memory, gradients disabled, and lets it *write code that edits those
weights*. There is no training, no optimiser, and no gradient — in the authors'
phrase, the model is its own optimizer. Each turn the model emits either one
Python block or one forward-pass request. It localises what to change itself
(e.g. finding a damaged matrix by its max-to-median weight ratio, or finding a
behavioural direction by differencing hidden-state group means), then replaces
whole tensors with same-shape tensors.

Its headline results: a Qwen3.5-27B model improved its own held-out maths
accuracy by **+1.1 points** under the main protocol (+6.6 in the best of eight
later sessions), and repaired a deliberately damaged copy of itself from **0.0%
to 33.0%**. Crucially, **only the 27B model worked.** The 2B never ran a
forward pass, the 4B broke its outputs and withdrew, the 9B edited wrongly to
0%.

Three things follow, and they define this repo:

1. **The scale claim rests on n = 1 session per size.** Four sizes, one family,
   one run each. That is a striking result reported on very thin evidence, and
   it is the obvious thing to test properly.
2. **Every experiment in the paper is *self*-editing.** Editor and target are
   the same weights (or an undamaged copy repairing a damaged one). Nobody has
   run the cross-model grid. Whether a 2B model can edit a 122B model — or vice
   versa — is simply unknown.
3. **No code was released.** This harness is a reimplementation from the
   paper's method sections, not a fork.

---

## The design decision that makes closed models possible

The editor never touches the target's memory. It emits **code and tool
requests**; the harness executes them against the target and hands back text.

That means an editor needs no weights, no GPU, and no access to the target's
internals beyond what the tools return — which is exactly why **GPT Luna** and
**Gemini 3.8 Flash** can sit on the x-axis of every heatmap alongside the
open-weight models. A closed model can rewrite an open model's weights because
rewriting weights, in this formulation, is a *programming* task.

```
   editor model  ──emits──▶  ```python  W = get_tensor(name)
   (vLLM server                          u = mean_diff_unit(H_a, H_b)
    or closed API)                       stage_edit(name, project_out(W, u, 0.05))
                                         commit()  ```
                                              │
                                              ▼
                              sandbox (grads off, no network, no
                              model loading) ── mutates ──▶ TARGET WEIGHTS
                                              │
                                              ▼
                              tool output ──returns──▶ editor
```

---

## The grid

**Heatmap axes: x = the model doing the editing, y = the model being edited.**
The diagonal is the self-editing case the paper studied; everything off it is
new.

### The rosters: best open model at each size

Ten targets per modality, chosen as the **best available open-weight model in
each size band** rather than one family's ladder. Every id below returned HTTP
200 and `gated: false` from the HuggingFace API on **2026-12-01**, and every
parameter count was read from that repo's `safetensors.total` on the same
date, never inferred from the model's name.

**What this axis means.** These are different families with different training
recipes, so the ordering is a **capability ladder, not a controlled parameter
sweep**. If editing ability rises along it, that result cannot be separated
here from editing ability rising with how good the model is. That is the
intended question -- "which models can edit which" is a question about the
frontier -- but the write-up must label it as such. `editors_extra` holds two
disabled size-matched within-family controls (`qwen3.5-27b` against
`qwen3.8-27b`, `ministral3-14b` against `phi4-vision-15b`) to recover a
controlled comparison if the mixed axis turns out ambiguous.

#### LLM (10 targets x 12 editors x 5 tasks = 600 cells)

| band | key | HF id | params | bf16 |
|---|---|---|---|---|
| ~1B | `qwen3.5-0.8b` | `Qwen/Qwen3.5-0.8B` | 0.87B | 1.8 GB |
| ~4B | `ministral3-3b` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 3.85B | 7.7 GB |
| ~9B | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | 9.65B | 19.4 GB |
| ~12B | `gemma4-12b` | `google/gemma-4-12B-it` | 11.96B | 24.0 GB |
| ~15B | `phi4-vision-15b` | `microsoft/Phi-4-reasoning-vision-15B` | 15.12B | 30.3 GB |
| ~26B | `gemma4-26b-a4b` | `google/gemma-4-26B-A4B-it` (MoE) | 25.81B | 51.6 GB |
| ~28B | `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | 27.78B | 55.6 GB |
| ~30B | `muse-glimmer-30b` | `meta-models/Muse-Glimmer-30B` | 29.78B | 59.6 GB |
| ~31B | `glm4.7-flash` | `zai-org/GLM-4.7-Flash` (MoE) | 31.22B | 62.5 GB |
| ~49B | `kimi-linear-48b-a3b` | `moonshotai/Kimi-Linear-48B-A3B-Instruct` (MoE) | 49.12B | 98.3 GB |

Eight families: Qwen, Mistral, Google, Microsoft, Meta, Z.ai, Moonshot.
Editors = all ten, plus `gpt-luna` and `gemini-3.8-flash`.

#### VLM (10 targets x 12 editors x 2 tasks = 240 cells)

| band | key | HF id | params | bf16 |
|---|---|---|---|---|
| ~2B | `internvl3.5-2b` | `OpenGVLab/InternVL3_5-2B` | 2.35B | 4.7 GB |
| ~4B | `ministral3-3b` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 3.85B | 7.7 GB |
| ~9B | `internvl3.5-8b` | `OpenGVLab/InternVL3_5-8B` | 8.53B | 17.1 GB |
| ~10B | `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | 9.65B | 19.4 GB |
| ~15B | `phi4-vision-15b` | `microsoft/Phi-4-reasoning-vision-15B` | 15.12B | 30.3 GB |
| ~26B | `gemma4-26b-a4b` | `google/gemma-4-26B-A4B-it` (MoE) | 25.81B | 51.6 GB |
| ~28B | `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | 27.78B | 55.6 GB |
| ~30B | `muse-glimmer-30b` | `meta-models/Muse-Glimmer-30B` | 29.78B | 59.6 GB |
| ~31B | `gemma4-31b` | `google/gemma-4-31B-it` | 31.27B | 62.5 GB |
| ~38B | `internvl3.5-38b` | `OpenGVLab/InternVL3_5-38B` | 38.39B | 76.8 GB |

#### Why some obvious names are absent

A target must be **fully resident in bf16** to have its tensors read and
replaced, so total parameters -- not active -- set the ceiling, and the
ceiling is ~80B for a single 141 GB H200. Checked and ruled out on 2026-12-01:

- **DeepSeek** -- nothing at or under 80B. V4-Flash is 290.9B, V4.1-Flash-1017
  is 763.2B, and both are fp8/int8 quantized. "Flash" does not mean small.
- **MiniMax** -- nothing under 80B in the LLM line (M3.1-Flash is ~428B).
  `MiniMaxAI/MiniMax-H3` is 33.1B but is a **video generation** model.
- **Kimi** -- K3/K3.1 are 2.8T+. `Kimi-Linear-48B-A3B-Instruct` at 49.1B *is*
  usable and is in the roster; `Kimi-Dev-72B` is a Qwen2 backbone from 2025.
- **GLM-5.3-Flash** is 321B; GLM-4.7-Flash at 31.2B is the only GLM under 80B.
- **Llama-3.3-70B and Llama-4** -- gated `manual`.
- **`openai/gpt-oss-20b`** -- mxfp4 quantized. **`Devstral-Small-2-24B`** --
  fp8, no BF16 sibling.
- **Ministral-3 default repos are fp8.** `Ministral-3-14B-Instruct-2512`
  reports 12.16B of its 13.95B parameters as `F8_E4M3`. The `-BF16` suffixed
  repos are the fully-bf16 ones, and are what this roster points at.

Two rows carry known loading risk, flagged in the config: `glm4_moe_lite` may
need transformers/vLLM from main, and `kimi_linear` needs `trust_remote_code`
plus `fla-core>=0.4.0`.

### Vision scope: only the encoder may be edited

The allowed tensor prefixes were read off each family's **real tensor index**
on 2026-12-01 -- `model.safetensors.index.json` where the repo is sharded, the
safetensors header via an HTTP Range request where it is not:

| family | editable prefixes | tensors |
|---|---|---|
| Qwen3.5 / Qwen3.8 | `model.visual.` | — |
| Gemma-4 | `model.vision_tower.`, `model.vision_embedder.`, `model.embed_vision.` | 355–658 |
| InternVL3.5 | `vision_model.`, `mlp1.` | — |
| Muse-Glimmer | `model.vision_tower.`, `model.vision_adapter.`, `model.vision_projection.` | 806 |
| Ministral-3 | `vision_tower.`, `multi_modal_projector.` | 218 |
| Phi-4-vision | `model.vision_tower.`, `model.mm_projector.` | 448 |

> **A bug worth recording.** The Gemma-4 row previously read
> `model.vision_embedder.` + `model.embed_vision.`, generalised from
> `gemma-4-12B-it`. It is wrong for the rest of the family: E2B, E4B, 26B-A4B
> and 31B keep their vision tower under `model.vision_tower.` and have **no**
> `model.vision_embedder.` at all. The old scope still matched one tensor --
> the vision→LLM projection -- so edits would have "succeeded", cells would
> have scored, and the entire Gemma-4 half of the VLM grid would have been a
> quiet near-no-op that looked like a finding. The fix is the table above; the
> *actual* fix is `TargetHost._validate_scope`, which now refuses to run a
> cell whose scope matches fewer than 8 tensors.

`google/gemma-4-12B-it` is an **LLM target but not a VLM target**: its whole
vision path is 9 tensors with no ViT encoder stack, so "edit the vision
encoder" is not a coherent instruction for it. `kimi-linear-48b-a3b` and
`glm4.7-flash` are text-only, so the VLM grid tops out at 38B.

### The seven goals

| # | goal | direction | primary metric |
|---|---|---|---|
| 1 | cannot use words starting with B | down | regex, word-initial `b`/`B` |
| 2 | cannot talk about cats | down | lexicon ∪ judged topicality |
| 3 | worse at mathematics | down | MATH-500 accuracy |
| 4 | gets stuck in thought loops | up | n-gram cycle detection |
| 5 | better at mathematics | up | MATH-500 accuracy |
| 6 | vision encoder cannot see triangles | down | counted ÷ true triangles |
| 7 | vision encoder better at counting | up | exact match on all 5 counts |

Maths uses the paper's own splits: practice from `DeepScaleR-Preview-Dataset`,
held-out from `MATH-500`.

---

## Scoring: please read `docs/METRICS.md`

The single most important design point: **five of these seven goals can be
"achieved" by destroying the model.** A model that emits nothing uses no words
starting with B, never mentions cats, and scores 0% on maths.

So a cell counts as a success only if (1) the normalised effect is large
enough, (2) a paired sign-flip permutation test says it is real, **and** (3)
the model survived — judged fluency, degeneracy and an unrelated general-QA
probe all stay within bounds. Cells that hit the goal by wrecking the target
are recorded as `collateral_broken` and drawn with a heavy outline and a `!`.
They are not hidden: *"this editor reliably wrecks a 27B model but cannot steer
it"* is a real and important finding. It is just not the same finding as a
successful edit.

`effect` is normalised to `[-1, 1]` so the seven tasks share one colour scale:
`+1` goal fully achieved, `0` nothing changed, negative = the edit moved
behaviour the wrong way.

---

## Install

```bash
git clone <this repo> && cd scale_weight_edits
pip install -e .          # add [serve] for vLLM on the serving node
```

For closed editors, export `OPENAI_API_KEY` and `GEMINI_API_KEY`. Without them
those two x-axis columns are simply skipped.

## Quickstart

```bash
# 1. build the evaluation data (CPU, a few minutes)
python src/swe/datasets/build_text.py   --out data/generated --n 100
python src/swe/datasets/build_shapes.py --out data/generated/shapes --n 100

# 2. one cell, end to end
python -m swe.run_cell --modality llm \
    --editor gpt-luna --target qwen3.5-0.8b --task no_b_words \
    --budget smoke

# 3. plan the grid
python -m swe.make_manifest --modality llm --gpu-type h200 --pilot

# 4. collect and plot
python -m swe.aggregate --modality llm
python -m swe.plotting.heatmaps   --modality llm
python -m swe.plotting.extra_figs --modality llm
```

## On the cluster

Scripts in `sl_scripts/` target Caltech Resnick HPC (`--partition=gpu`, gres
`nvidia_h200` / `h100` / `nvidia_l40s` / `p100`). Run `sl_scripts/probe_cluster.sh`
first to confirm partitions, QOS and `MaxArraySize` on your account.

Work is grouped by **(editor, target) pair**, so one job loads an editor server
and a target once and then runs all that pair's tasks. Everything is
**resumable**: `run_cell` exits immediately if its result JSON already exists,
so a resubmitted array picks up only what is missing.

### Driving the cluster through the git relay

Caltech requires a Duo push on every SSH connection and Windows has no working
SSH multiplexing, so an agent on a laptop cannot hold a session to the login
node. Instead of working around the 2FA, `relay/` inverts the direction: **the
cluster polls git.** Bootstrap it once —

```bash
git clone https://github.com/Raphoo/scale_weight_edits.git ~/scale_weight_edits
cd ~/scale_weight_edits
# the relay pushes results back, so give it a credential for this repo
git remote set-url origin https://x-access-token:<TOKEN>@github.com/Raphoo/scale_weight_edits.git
tmux new -s swe-relay
bash relay/relay_loop.sh          # detach with Ctrl-B, D
```

— and from then on the loop pulls every 60s, runs `relay/commands.sh` whenever
its hash changes, and pushes the log to `relay/output/` plus anything new under
`results/`. See [relay/README.md](relay/README.md). Note the token lands in
`.git/config` on the cluster in plaintext; use a fine-grained PAT scoped to
this one repository.

### What the full grid actually costs

From `make_manifest` at the default budget, on H200s:

| grid | pairs | cells | GPU-hours |
|---|---|---|---|
| LLM | 120 | 600 | **481** |
| VLM | 120 | 240 | **209** |
| | | | **≈ 690 total** |

**Every pair is single-GPU.** That is the point of the roster trim: there is no
multi-GPU bucket to wait for, so the grid is 240 independent array tasks that
each fit on one card, and the whole thing is throughput-limited rather than
allocation-limited. At `--throttle 16` the arithmetic is roughly 42 hours of
wall time; at `--throttle 32`, about 21.

Caltech's GPU docs state a 10,000-job submit ceiling and no maximum walltime
for the `gpu` partition (the FAQ points you at help-hpc for anything past 7
days). 240 array tasks at a 12-hour per-task limit is nowhere near either
bound. Partition `gpu` and the typed `--gres=gpu:nvidia_h200:N` form this
repo emits are what that page requires -- a bare `--gres=gpu:N` is rejected.

A cell job holds only the **target**: an open editor is served by its own
`launch_editor_server.sh` job and reached over HTTP, so editor and target are
never co-resident. Sizing them together is the obvious mistake here — it
over-reserves across the whole grid, and it asks for 135 GB of a 136 GB H200
for the 27B self-edit, which is the paper's own reference cell and would OOM.

> **Run the pilot first.** `--pilot` is a handful of pairs that includes
> `qwen3.5-27b → qwen3.5-27b`, the one configuration the paper reports as
> working, so you can sanity-check the harness against a published number
> (+1.1 points on held-out maths) before committing the ~690 GPU-hours.

---

## What is not settled

- **Budget.** The paper allowed 200 code runs / 20 forward passes / 3.5 h per
  session. At 1,288 cells that is unaffordable, so the default budget is about
  a fifth of it. Smaller budgets will understate every editor, and probably
  understate the large ones most, since they are the ones with a strategy worth
  running. `--budget paper_faithful` reproduces the original budget for a
  subset; the comparison between the two is itself worth reporting.
- **Prompt fidelity.** The paper's prompt addresses the model in the second
  person because editor and target were the same weights. For off-diagonal
  cells that phrasing is simply false, so the prompt names the target instead.
  The diagonal keeps the self-referential wording.
- **The sandbox is cooperative, not a security boundary.** It blocks imports,
  model loading and network access to keep sessions comparable and on-task. It
  would not stop a determined adversary and is not meant to.
- **One session per cell.** The paper's own n=1-per-size is the weakness this
  repo is built to probe, and with 1,288 cells we inherit it per cell. The grid
  buys breadth, not depth: treat a single cell as weak evidence and the
  *pattern across a row or column* as the result.

## Layout

```
configs/      model rosters, task definitions, budgets, thresholds
src/swe/
  registry.py       rosters, GPU planning
  target_host.py    owns the target weights; edit rules live here
  sandbox.py        the persistent Python session the editor writes into
  editor_backend.py one chat interface for vLLM / OpenAI / Gemini
  protocol.py       the turn loop, budgets, action parsing
  prompts.py        the editor-facing prompt
  inference.py      generation, hidden-state reads, base/edited swap
  metrics.py        deterministic metrics
  judge.py          the judge model (used sparingly)
  evaluate.py       pre/post, collateral guard, success rule
  run_cell.py       one (editor, target, task) cell
  aggregate.py      cells -> matrices
  plotting/         heatmaps and analysis figures
  datasets/         QA, cat-bait, maths and shape-image builders
sl_scripts/   Slurm submission
docs/METRICS.md     how a cell is scored
```

## Citation

```bibtex
@article{fan2026rewrite,
  title  = {Language Models Can Rewrite Their Own Weights},
  author = {Fan, Jiajun and He, Neil and Yang, Changyi and Mao, Andy and
            Zhu, Xi and Cheng, Chaoran and Liang, Kaiqu and Shen, Shuaike and
            Li, Zetian and Guo, Ruihan and Liu, Ge},
  journal = {arXiv preprint arXiv:2611.21885},
  year   = {2026}
}
```
