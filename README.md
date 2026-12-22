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

## The experiment (run v1)

1. **Two models from the same family** whose notes have the same shape: Qwen3-0.6B and Qwen3-1.7B (one 12 GB GPU).
2. **Built the translator** (our own implementation of Heo et al.'s method, not their code): both models read 64 web texts (FineWeb-Edu), and we learned a linear "dictionary" from one model's notes to the other's, in both directions.
3. **Built 20 long chats:** 4 CoQA stories glued together, up to 15 questions each, giving 48–60 turns.
4. **The models alternate answering**, large model first.
5. **Every chat was played 3 ways side by side:** prefill, segment-wise, naive.
6. **Same history for all three:** after each turn the *true* answer goes into the chat (teacher forcing), so the only difference between versions is the notes.
7. **Measured every turn:** F1, KL vs. prefill, and surprise.
8. **Decision rules were written down before running** (`thresholds.json`), so the test was fair.

## The graphs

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

## Paired growth test (run v1)

Does drift actually **grow** during a chat? For each chat: its average drift in turns 41+ minus its own average in turns 1–10. Comparing each chat with itself cancels out "some chats are just harder". If the 95% CI includes 0, growth isn't proven.

| | Growth in F1 drift (95% CI) | Growth in KL (95% CI) | Grows? |
|---|---|---|---|
| Segment-wise | +4.3 pp (−2.2 to +10.6) | +0.06 (−0.14 to +0.26) | **Not proven** |
| Naive | +17.8 pp (+9.0 to +26.5) | +7.67 (+6.46 to +8.92) | **Yes** |

Segment-wise translation costs about 9 pp from the start (average F1 drift +9.2 pp, CI +7.7 to +10.7) and then stays roughly level. Naive keeps getting worse.

**Note on the decision:** the rule written before run v1 asked whether late drift was *large* (over 3 pp), not whether it *grows*, and printed PIVOT. With the corrected rule (does it grow?), the same data gives **DROP**. Both mean the same thing for the project: a smart refresh over long chats has nothing to fix. The corrected rule is in `thresholds.json` for run v2.

## Caveats

- **One small model pair** (Qwen3-0.6B ↔ 1.7B). Larger pairs may behave differently.
- **Our own implementation** of Heo et al.'s translator, not their code, and not checked against their published results.
- **Translator fit on 64 texts** (Heo et al. used 500). A better translator could shrink the ~9 pp cost.
- **Only 20 chats.** Small differences between chats could be missed.
- **The chat history uses the true answers** (teacher forcing), not the models' own answers, as a real chat would.
- **KL can't be compared across model sizes**: a larger model's more confident predictions inflate it.
- **Run v1's single-handoff check was broken**: it asked each story's first question with no example before it, so the 1.7B answered blanks (`____`, native F1 0.011) and `results/v1/handoff_report.json` is meaningless. Fixed for run v2.

## Run v2: what changes (results pending)

| Change | Why |
|---|---|
| **Positions 0–3 computed by the receiver:** the model about to answer makes its own notes for the first 4 tokens instead of using translated ones (`--native-prefix 4`) | Models park attention on the first tokens ("attention sinks"), so every later word depends on them, and their unusual values are likely translated badly |
| **Control condition `sw_nofix`:** segment-wise without that fix, in the same run | Measures the fix's effect directly |
| **`sw_doc`:** re-read the whole chat instead of receiving a translated page of 100+ tokens (a story). 4 re-reads per chat | Run v1's drift switched on exactly when a translated story was used |
| **`sw_timer`:** re-read on fixed turns, the same number of times per chat as `sw_doc` (turns 12, 24, 36, 48 for a 60-turn chat) | Fair comparison: same number of re-reads, different timing |
| **`check_handoff.py` asks the 3rd question**, with the story and first two Q&As as context | The v1 bug above; now matches the kill test's format |
| **Decision rule asks whether drift grows** | See the note above |

Six conditions in total: prefill, `sw_nofix`, `sw`, `nv`, `sw_doc`, `sw_timer`. Analysis adds `fig4_variants.png` (all segment-wise variants side by side, with tokens re-read) and two paired comparisons: fix vs. no fix, and re-read-after-a-long-page vs. timer.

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
