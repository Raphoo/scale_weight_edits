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

### LLM roster (12 targets × 14 editors × 5 tasks = 840 cells)

Targets span 0.8B → 122B and include three MoEs. All Hugging Face IDs were
verified to resolve on 2026-11-30.

| key | HF id | params | MoE |
|---|---|---|---|
| `qwen3.5-0.8b` … `qwen3.5-27b` | `Qwen/Qwen3.5-{0.8B,2B,4B,9B,27B}` | 0.8–27B | no |
| `qwen3.5-35b-a3b` | `Qwen/Qwen3.5-35B-A3B` | 35B (3B active) | yes |
| `qwen3.5-122b-a10b` | `Qwen/Qwen3.5-122B-A10B` | 122B (10B active) | yes |
| `gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-31b` | `google/gemma-4-*-it` | 2–31B | no |
| `gemma4-26b-a4b` | `google/gemma-4-26B-A4B-it` | 26B (4B active) | yes |

Editors = all of the above, plus `gpt-luna` (`gpt-6-luna`) and
`gemini-3.8-flash`. `Qwen/Qwen3.5-397B-A17B` is configured but disabled; enable
it in `configs/models_llm.yaml` if you have 8× H200 free.

### VLM roster (14 targets × 16 editors × 2 tasks = 448 cells)

Here **only the vision encoder may be edited**. The allowed tensor prefixes
were read off each repo's actual tensor index, not guessed:

| family | editable prefixes |
|---|---|
| Qwen3.5 | `model.visual.` |
| Gemma-4 | `model.vision_embedder.`, `model.embed_vision.` |
| InternVL3.5 | `vision_model.`, `mlp1.` |

Qwen3.5 and Gemma-4 are natively multimodal, so the VLM grid reuses those
checkpoints; InternVL3_5 (2B–38B, incl. a 30B-A3B MoE) adds a third family with
a classic separate vision tower.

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
| LLM | 168 | 840 | **877** |
| VLM | 224 | 448 | **380** |
| | | | **≈ 1,257 total** |

154 of the 168 LLM pairs are single-GPU; the 14 that need four are the ones
editing a 122B MoE target. Every VLM pair is single-GPU.

A cell job holds only the **target**: an open editor is served by its own
`launch_editor_server.sh` job and reached over HTTP, so editor and target are
never co-resident. Sizing them together is the obvious mistake here — it
over-reserves across the whole grid, and it asks for 135 GB of a 136 GB H200
for the 27B self-edit, which is the paper's own reference cell and would OOM.

> **Run the pilot first.** `--pilot` is a handful of pairs that includes
> `qwen3.5-27b → qwen3.5-27b`, the one configuration the paper reports as
> working, so you can sanity-check the harness against a published number
> (+1.1 points on held-out maths) before committing ~1,500 GPU-hours.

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
