# kill-test

**Question:** when two models take turns in a long chat and pass translated notes (KV caches) to each other, does the translation error build up over time, and differently for different chats? If not, a "smart refresh" has nothing to fix.

## What the numbers mean

### The cast
| Term | Meaning |
|---|---|
| **S / L** | **S**mall model (Qwen3-0.6B) and **L**arge model (Qwen3-1.7B). "0.6B" = 0.6 billion adjustable numbers inside the model |
| **KV cache** | The model's "notes" on everything said so far |
| **Prefill** | Re-reading the whole chat to make fresh notes. Accurate but expensive |
| **Translator (mapper)** | Math that converts one model's notes into the other's shorthand ([Heo et al.](https://arxiv.org/abs/2608.03893)) |
| **Turn** | One question + one answer. A **chat** (session) is ~60 turns |
| **CoQA** | Public dataset of stories, each with a chain of questions and true answers |

### The three versions
| Name | What happens at each handoff |
|---|---|
| **prefill** | The answering model re-reads everything itself. Gold standard |
| **sw** (segment-wise) | Each model keeps its own notes. Each new page is translated **once**, from the notes of the model that read it |
| **nv** (naive) | One shared set of notes, **fully re-translated** at every handoff, including pages that were already translations (a photocopy of a photocopy) |

### The scores
| Term | Meaning |
|---|---|
| **F1** | How right an answer is: word overlap with the true answer, 0 to 1. It combines *precision* (of the words said, how many were right) and *recall* (of the right words, how many were said). True *"Mark Twain"* vs. said *"The writer is Mark Twain"* → precision 2/4, recall 2/2 → F1 = 0.67 |
| **pp** | Percentage points: plain subtraction of percentages (70% vs. 60% = 10 pp) |
| **Drift** | prefill's F1 − the other version's F1, in pp. **Positive = worse than re-reading** |
| **KL** (KL divergence) | How differently the model is "thinking" right before it answers: compares its probabilities for every possible next word with prefill's. 0 = identical, ~0.1 = nearly the same, ~1 = noticeably different, ~10 = wildly different. Unit: nats. Less noisy than F1 |
| **Surprise** | How unexpected the new question's words were to the model (average −log probability). Our proposed warning sign |

### The statistics
| Term | Meaning |
|---|---|
| **95% CI** | Range that very likely holds the true average, given only 20 chats. **If it includes 0, "no effect" can't be ruled out.** Computed by bootstrapping (resampling the chats thousands of times) |
| **p** (permutation test) | For "do chats differ?": the chance of differences this big if all chats were really the same. Below 0.05 = they really differ |
| **Spearman ρ** | Does one thing rise when another rises? −1 to +1, 0 = no relationship. Our bar for "the warning sign works" was 0.3 |
| **Oracle version** | The signal computed with information you wouldn't have in real use (prefill's own surprise): the best it could do |
| **Paired growth** | Each chat's late drift minus its *own* early drift, so harder chats don't skew the result |

## Version 1: the experiment

1. **Two models from the same family** whose notes have the same shape: Qwen3-0.6B and Qwen3-1.7B (one 12 GB GPU).
2. **Built the translator** (our own implementation of Heo et al.'s method, not their code): both models read 64 web texts (FineWeb-Edu), and we learned a linear "dictionary" from one model's notes to the other's, in both directions.
3. **Built 20 long chats:** 4 CoQA stories glued together, up to 15 questions each, giving 48–60 turns.
4. **The models alternate answering**, large model first.
5. **Every chat was played 3 ways side by side:** prefill, segment-wise, naive.
6. **Same history for all three:** after each turn the *true* answer goes into the chat (teacher forcing), so the only difference between versions is the notes.
7. **Measured every turn:** F1, KL vs. prefill, and surprise.
8. **Decision rules were written down before running** (`thresholds.json`), so the test was fair.

## Version 1: the graphs

Run v1: `results/v1/results.jsonl` (20 chats), plots in `results/v1/analysis/`. Blue = segment-wise, red = naive.

### 1. Does error build up over a long chat? (`fig1_drift_vs_turn.png`)

![Drift vs. turn](results/v1/analysis/fig1_drift_vs_turn.png)

- **x-axis:** turn (1–60). **Faint lines:** individual chats. **Bold lines:** average over the 20 chats (5-turn smoothing). **Dashed grey line:** turn 50, where "late" starts.
- **Left, F1 drift** (points worse than always re-reading): single chats swing between −100 and +100 because one answer is often fully right or fully wrong, so read the bold lines. Red climbs from ~15 to ~50–60 by turn 20, then levels off; blue stays around 5–15.
- **Right, KL** (how differently the model thinks than when it re-reads): red climbs steadily from ~1 to ~12; blue stays flat near 0.5.
- Red levels off on the left but not on the right because F1 has a ceiling: once answers are mostly wrong they can't get much worse, while KL keeps measuring the notes getting blurrier.
- **Reading:** naive re-translation piles up errors; segment-wise pays a small fixed cost and doesn't build up. The right panel is the clearest picture of the result.

### 2. Does the "surprise" warning sign go up before the notes get blurry? (`fig3_signal.png`)

![Signal vs. upcoming drift](results/v1/analysis/fig3_signal.png)

- **Each dot:** one segment-wise turn of one chat (~1,000 dots).
- **x-axis:** the warning sign: how surprised the model was by the new question, minus its own recent average (right = more surprised than usual).
- **y-axis:** how blurry the notes actually got over the next 3 turns (average KL).
- If the sign worked, the cloud would tilt up to the right. It is a shapeless blob around 0 with no tilt: **Spearman ρ = −0.01**.
- **Reading:** the warning sign doesn't predict blur. It compares the model with its own recent average, so steady blur cancels out, and odd or hard questions raise surprise for reasons unrelated to the notes.

## Version 1: paired growth test

Does drift actually **grow** during a chat? For each chat: its average drift in turns 41+ minus its own average in turns 1–10. Comparing each chat with itself cancels out "some chats are just harder". If the 95% CI includes 0, growth isn't proven.

| | Growth in F1 drift (95% CI) | Growth in KL (95% CI) | Grows? |
|---|---|---|---|
| Segment-wise | +4.3 pp (−2.2 to +10.6) | +0.06 (−0.14 to +0.26) | **Not proven** |
| Naive | +17.8 pp (+9.0 to +26.5) | +7.67 (+6.46 to +8.92) | **Yes** |

Segment-wise translation costs about 9 pp from the start (average F1 drift +9.2 pp, CI +7.7 to +10.7) and then stays roughly level. Naive keeps getting worse.

**Note on the decision:** the rule written before run v1 asked whether late drift was *large* (over 3 pp), not whether it *grows*, and printed PIVOT. With the corrected rule (does it grow?), the same data gives **DROP**. Both mean the same thing for the project: a smart refresh over long chats has nothing to fix. The corrected rule is in `thresholds.json` for run v2.

## Version 1: caveats

- **One small model pair** (Qwen3-0.6B ↔ 1.7B). Larger pairs may behave differently.
- **Our own implementation** of Heo et al.'s translator, not their code, and not checked against their published results.
- **Translator fit on 64 texts** (Heo et al. used 500). A better translator could shrink the ~9 pp cost.
- **Only 20 chats.** Small differences between chats could be missed.
- **The chat history uses the true answers** (teacher forcing), not the models' own answers, as a real chat would.
- **KL can't be compared across model sizes**: a larger model's more confident predictions inflate it.
- **Run v1's single-handoff check was broken**: it asked each story's first question with no example before it, so the 1.7B answered blanks (`____`, native F1 0.011) and `results/v1/handoff_report.json` is meaningless. Fixed for run v2.

## Version 2: the experiment

Same models, same 20 chats, same three basic versions and same measurements as v1. The translator was refit on 64 FineWeb-Edu texts (not the same 64 as v1), on one 16 GB GPU (RTX A4000). What changed:

1. **Positions 0–3 are computed by the receiver:** the model about to answer makes its own notes for the first 4 tokens instead of using translated ones. Models park attention on the first tokens ("attention sinks"), so every later word depends on them.
2. **Every chat was played 6 ways side by side:**

   | Name | What happens at each handoff |
   |---|---|
   | **prefill** | Re-reads everything. Gold standard |
   | **sw_nofix** | Segment-wise as in v1, with positions 0–3 translated. The control for change 1 |
   | **sw** | Segment-wise with the positions 0–3 fix |
   | **sw_timer** | `sw`, plus 4 evenly spaced full re-reads per chat |
   | **sw_doc** | `sw`, plus a full re-read whenever the model would receive a translated page of 100+ tokens (a story). Also 4 per chat |
   | **nv** | Naive, with the positions 0–3 fix |

3. **`check_handoff.py` was fixed:** it asks the 3rd question, with the story and first two Q&As as context.
4. **The decision rule asks whether drift *grows***, not whether it is large. It was written down before running (`thresholds.json`).

## Version 2: the graphs

Run v2: `results/v2/results_v2.jsonl` (20 chats), plots in `results/v2/analysis/`, full log in `results/v2/kill_test.log`.

### 1. Does error build up over a long chat? (`fig1_drift_vs_turn.png`)

![Drift vs. turn, v2](results/v2/analysis/fig1_drift_vs_turn.png)

- **Axes and lines:** same as v1's graph. Blue = segment-wise (`sw`), red = naive (`nv`), both with the positions 0–3 fix.
- **Left, F1 drift:** red climbs to ~45 within 10 turns, then moves between ~35 and ~65. Blue stays mostly between 3 and 15.
- **Right, KL:** red rises to ~3.5 within 10 turns and then stays around 3–4, instead of climbing to ~12 as in v1. Blue stays below 1, drifting up slightly.
- **Reading:** segment-wise is still far better than naive. Naive's KL no longer runs away, probably because of the positions 0–3 fix, but its answers are still mostly wrong (F1 0.23 vs. 0.66 for prefill).

### 2. Does the "surprise" warning sign go up before the notes get blurry? (`fig3_signal.png`)

![Signal vs. upcoming drift, v2](results/v2/analysis/fig3_signal.png)

- **Axes and dots:** same as v1's graph.
- Still a shapeless blob with no tilt: **Spearman ρ = −0.03**.
- **Reading:** same result as v1. The warning sign doesn't predict blur.

### 3. Which segment-wise variant works best? (`fig4_variants.png`)

![Segment-wise variants, v2](results/v2/analysis/fig4_variants.png)

- **Each bar:** one variant's average over the whole chat. **Lower is better**; 0 = as good as always re-reading. **Black lines:** 95% CI. **Left:** F1 drift. **Right:** KL.
- **Grey vs. blue (positions 0–3 fix):** almost the same height.
- **Orange vs. green (timer vs. re-read after a long page):** same number of re-reads, but green is far lower, and its F1 CI includes 0.
- **Reading:** *when* you re-read matters more than *how often*. Re-reading right after a story removes nearly all the measured drift.

## Version 2: paired growth test

Same test as v1: each chat's turns 41+ minus its own turns 1–10.

| | Growth in F1 drift (95% CI) | Growth in KL (95% CI) | Grows? |
|---|---|---|---|
| Segment-wise (`sw`) | +5.8 pp (−0.6 to +12.2) | +0.20 (+0.01 to +0.39) | **Not proven in F1**; small rise in KL |
| Segment-wise, no fix (`sw_nofix`) | +5.1 pp (−1.9 to +12.3) | +0.23 (+0.03 to +0.43) | **Not proven in F1**; small rise in KL |
| Timer (`sw_timer`) | +0.9 pp (−5.8 to +8.0) | +0.07 (−0.12 to +0.29) | **Not proven** |
| Re-read after a long page (`sw_doc`) | +1.3 pp (−2.1 to +4.4) | +0.02 (−0.06 to +0.08) | **Not proven** |
| Naive (`nv`) | +14.6 pp (+4.3 to +24.8) | +1.07 (+0.40 to +1.70) | **Yes** |

**Decision: DROP**, by the rule set beforehand (F1 growth CI includes 0). It is a close call: the F1 CI only just includes 0, and KL shows a small rise. So build-up is *not proven*, which is not the same as *proven absent*. Chats again drift alike (p = 0.47).

## Version 2: comparisons

Average over the whole chat, compared within each chat. Positive = the second one is better.

| Comparison | F1 (95% CI) | KL (95% CI) | Result |
|---|---|---|---|
| Positions 0–3: translated vs. fixed | +0.7 pp (−0.2 to +1.8) | +0.03 (+0.02 to +0.05) | Tiny KL gain, F1 gain not proven |
| Timer vs. re-read after a long page | +5.1 pp (+3.3 to +7.0) | +0.25 (+0.20 to +0.30) | **Re-reading after a long page is better** |

**Where the drift comes from** (`sw`): +14.5 pp when the answering model got the current story translated, +3.6 pp when it read that story itself.

**Single handoff** (fixed check, 50 questions per direction):

| Direction | F1, reads it itself | F1, translated notes | Kept |
|---|---|---|---|
| Small → large | 0.68 | 0.57 | 83% |
| Large → small | 0.65 | 0.42 | 64% |

**What `sw_doc` costs.** Its accuracy is nearly perfect, but it is not yet a saving. Average tokens per chat that the receivers read, not counting each new message:

| Strategy | Tokens read | Average F1 drift |
|---|---|---|
| Re-read the whole chat at every turn | ~67,400 | 0 |
| `sw_doc` | ~4,800 | +0.8 pp |
| Each model keeps its own notes and reads only the pages it missed, no translator | **~2,200** | 0 |

The last row is the baseline to beat: if both models can keep their own notes, which segment-wise needs anyway, simply reading the missed pages is cheaper than `sw_doc` *and* exact. Reading only the missed **long** pages and translating the short ones would take ~1,400 tokens, but that version has not been tested. Stories are about two thirds of the text here, so there is little left to save by translating the rest.

**Bottom line:** the problem is not slow build-up but translating long, important pages. The useful question is which pages are safe to translate, not when to refresh.

## Version 2: extra caveats

The caveats above still apply (except the broken single-handoff check), plus:

- **Same 20 chats as v1**, so v2 is a repeat with changes, not independent confirmation. As expected, `sw_nofix` matches v1's segment-wise (+9.5 vs. +9.2 pp).
- **No "naive without the fix" control in v2.** Naive improved from v1 (average KL 6.5 → 3.2), but the translator was also refit on different texts, so the fix is the likely cause, not a proven one.
- **`sw_doc` was tested where it should do well:** every long page is a story that the next questions are about. Chats with long but unimportant pages may look different.
- **The large → small translator is weak** (64% kept), so part of the drift may be the translator rather than translation in general.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q                                  # ~10 s on CPU, checks the plumbing with tiny random models

# 0. Agree on thresholds.json FIRST (what counts as drop / pivot / go). Don't change it after.
python scripts/fit_mapper.py    --pair 4b-8b         # 1. fit translators: small->large and large->small
python scripts/check_handoff.py --run runs/4b-8b     # 2. sanity check: does ONE handoff work?
python scripts/run_kill_test.py --run runs/4b-8b --results results_v2.jsonl   # 3. 20 chats x ~60 turns x 6 versions
python scripts/analyze.py       --run runs/4b-8b --results results_v2.jsonl   # 4. plots + comparisons + decision
```

Step 3 can be stopped and restarted; finished chats are skipped. Its settings are saved next to the results file, and restarting with different settings is refused, so old and new results never mix. Step 4 writes to `<run>/analysis_v2/`.

### On a Slurm cluster (one job runs all four steps)

```bash
sbatch scripts/slurm_kill_test.sh        # from the repo folder on the login node; waits in the queue
squeue -u $USER                          # PD = waiting, R = running
tail -f kill-test-<jobid>.log            # watch progress
```

The job checks the GPU's memory first (stops if under 11 GB), works on the compute machine's own disk, and copies the results to `results/v2/` when it ends, even if a step fails. Settings: `VENV=~/my-env` (a Python environment to activate) and `PAIR=1.7b-4b`, e.g. `VENV=~/kt-env sbatch scripts/slurm_kill_test.sh`. If the compute machines have no internet, first run `python3 scripts/download_data.py --out data/` and download both models on the login node; the job then uses `data/` and the cached models.

### Which model pair for your GPU

All pairs below are "matched-KV" (8 KV heads, head size 128), which the mapper needs. Same tokenizer, so pages line up token for token.

| `--pair` | Models | Rough GPU memory |
|---|---|---|
| `0.6b-1.7b` | Qwen3-0.6B ↔ 1.7B | ~12–16 GB, or 4–8 GB with the large model on the CPU (below) |
| `1.7b-4b` | Qwen3-1.7B ↔ 4B | ~24 GB (add `--mapper-dtype bfloat16` to steps 2–3 if tight) |
| `4b-8b` (default) | Qwen3-4B ↔ 8B | ~40 GB |
| `8b-32b` | Qwen3-8B ↔ 32B (a pair Heo et al. tested) | 80 GB+, or two GPUs: `--devices cuda:0,cuda:1` |

Out of memory while fitting? Use `--group-size 2` (or 1). These numbers are estimates: about 2 bytes per model parameter, plus the translators and fitting buffers.

### Small GPU (under ~8 GB): small model on the GPU, large model on the CPU

Results are the same; only speed changes. The 1.7B model on the CPU makes its turns slow, so expect hours (an overnight run).

```bash
python scripts/fit_mapper.py    --pair 0.6b-1.7b --devices cuda,cpu --group-size 1
python scripts/check_handoff.py --run runs/0.6b-1.7b --mapper-dtype bfloat16 --mapper-device cuda
python scripts/run_kill_test.py --run runs/0.6b-1.7b --mapper-dtype bfloat16 --mapper-device cuda --results results_v2.jsonl
python scripts/analyze.py       --run runs/0.6b-1.7b --results results_v2.jsonl
```

- Fitting runs each model over the calibration texts **once** and keeps their notes on disk while it works:
  about 15 GB for `0.6b-1.7b` with the default 64 texts, plus ~3.8 GB for the two saved translators.
- `--devices` is remembered in `run_config.json`, so steps 2–3 reuse it.
- Try `run_kill_test.py --n-sessions 2` first: it prints seconds per chat, so you can estimate the full run.
- The 1.7B model needs about 7 GB of normal RAM on the CPU (it runs in float32 there).

### Out of disk space / `basic_ios::clear: iostream error` when saving

School home folders usually have a storage quota (check `quota -s`). Put the big files on the machine's local disk:
`--cache-dir /tmp/$USER-cache --out /tmp/$USER-run`, then pass `--run /tmp/$USER-run` to the later steps.
Copy the results file and analysis folder back home at the end, because `/tmp` can be wiped. Or use fewer texts with `--n-calib 32`.

### pytest crashes with `substitute_in_graph expects a function ... ansible`

Another pytest add-on on that computer (Ansible's) breaks PyTorch. Our tests need no add-ons, so turn them off:
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`

### GPU nodes without internet (common on university clusters)

On a machine with internet:
```bash
python scripts/download_data.py --out data/
huggingface-cli download Qwen/Qwen3-4B && huggingface-cli download Qwen/Qwen3-8B
```
Then add `--calib-text-file data/calib.txt` to step 1 and `--coqa-file data/coqa_validation.json` to steps 2–3.
