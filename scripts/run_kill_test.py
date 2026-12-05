"""Step 3: play long CoQA chats several ways side by side (see killtest/runner.py).

    python scripts/run_kill_test.py --run runs/4b-8b --results results_v2.jsonl

Appends one line per turn to <run>/<results>. Safe to stop and restart: finished chats
are skipped. Settings are saved next to the results; restarting with different settings
is refused, so old and new results never mix (use a new --results name instead).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from killtest.data import load_coqa, make_sessions, tokenize_session  # noqa: E402
from killtest.load import load_json, load_pair, save_json  # noqa: E402
from killtest.mapper import Mapper  # noqa: E402
from killtest.runner import CONDITIONS, DEFAULT_CONDITIONS, run_session  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n-sessions", type=int, default=20)
    ap.add_argument("--stories-per-session", type=int, default=4)
    ap.add_argument("--max-q", type=int, default=15, help="questions per story (4 x 15 = 60 turns)")
    ap.add_argument("--first", default="L", choices=["S", "L"],
                    help="who answers turn 1 (default L, so the small model receives from the large one first)")
    ap.add_argument("--max-new", type=int, default=24, help="max answer tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--coqa-file", help="local JSON copy of CoQA (see scripts/download_data.py)")
    ap.add_argument("--devices")
    ap.add_argument("--mapper-dtype", default="float32", choices=["float32", "bfloat16"],
                    help="bfloat16 halves the translators' memory (use it on small GPUs)")
    ap.add_argument("--mapper-device", help="put both translators here, e.g. 'cuda' (default: next to the receiving model)")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help=f"comma-separated, from: {', '.join(CONDITIONS)}")
    ap.add_argument("--native-prefix", type=int, default=4,
                    help="the receiver computes its own notes for this many first tokens (positions 0..N-1)")
    ap.add_argument("--doc-tokens", type=int, default=100, help="a page at least this long counts as a long document")
    ap.add_argument("--results", default="results.jsonl", help="results file name inside the run folder")
    a = ap.parse_args()
    conditions = [c.strip() for c in a.conditions.split(",") if c.strip()]

    cfg = load_json(os.path.join(a.run, "run_config.json"))
    models, tok = load_pair(cfg["small"], cfg["large"], a.devices or cfg.get("devices"))
    dt = getattr(torch, a.mapper_dtype)
    mappers = {}
    for src, tgt in (("S", "L"), ("L", "S")):
        mp = Mapper.load(os.path.join(a.run, f"mapper_{src}2{tgt}.pt"), models[src].config, models[tgt].config)
        mappers[(src, tgt)] = mp.to(a.mapper_device or models[tgt].device, dt)

    sessions = make_sessions(load_coqa(a.split, a.coqa_file), a.n_sessions, a.stories_per_session, a.max_q, a.seed)
    save_json(dict(args=vars(a), sessions=sessions), os.path.join(a.run, "sessions.json"))

    out_path = os.path.join(a.run, a.results)
    settings = dict(conditions=conditions, native_prefix=a.native_prefix, doc_tokens=a.doc_tokens, seed=a.seed,
                    n_sessions=a.n_sessions, stories_per_session=a.stories_per_session, max_q=a.max_q,
                    first=a.first, max_new=a.max_new, mapper_dtype=a.mapper_dtype)
    settings_path = out_path + ".settings.json"
    if os.path.exists(out_path):
        old = load_json(settings_path) if os.path.exists(settings_path) else None
        if old != settings:
            raise SystemExit(f"{out_path} already holds results from different settings"
                             f"{'' if old else ' (or from the first version of this script)'}.\n"
                             f"Use a new name, e.g. --results results_v2.jsonl, so old and new results don't mix.")
    save_json(settings, settings_path)
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            recs = [json.loads(l) for l in f if l.strip()]
        per = {}
        for r in recs:
            per[r["session_id"]] = per.get(r["session_id"], 0) + 1
        done = {s["session_id"] for s in sessions if per.get(s["session_id"], 0) == len(s["turns"])}
        partial = set(per) - done
        if partial:  # drop half-finished chats so they rerun cleanly
            with open(out_path, "w") as f:
                for r in recs:
                    if r["session_id"] not in partial:
                        f.write(json.dumps(r) + "\n")
    other = {"S": "L", "L": "S"}
    for sess in sessions:
        if sess["session_id"] in done:
            continue
        t0 = time.time()
        segs = tokenize_session(sess, tok)
        order = [a.first if t % 2 == 0 else other[a.first] for t in range(len(segs))]
        recs = []
        with open(out_path, "a") as f:
            for rec in run_session(models, mappers, sess, segs, order, tok, max_new=a.max_new, conditions=conditions,
                                   native_prefix=a.native_prefix, doc_tokens=a.doc_tokens):
                f.write(json.dumps(rec) + "\n"); f.flush()
                recs.append(rec)
        shown = [c for c in recs[0] if c.endswith("_f1") and not c.endswith("agree_f1")]
        f1s = " ".join(f"{c[:-3]} {np.mean([r[c] for r in recs]):.2f}" for c in shown)
        print(f"chat {sess['session_id'] + 1}/{len(sessions)}: {len(recs)} turns, "
              f"{sum(len(s['ids']) for s in segs)} tokens, {time.time() - t0:.0f}s | F1: {f1s}")
    print(f"\ndone. Next: python scripts/analyze.py --run {a.run} --results {a.results}")


if __name__ == "__main__":
    main()
