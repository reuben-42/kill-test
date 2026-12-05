"""Step 2: sanity check ONE handoff before running long chats.

    python scripts/check_handoff.py --run runs/4b-8b

For each CoQA story: the receiving model reads the 3rd question itself, but gets the story
and the first two questions + answers as translated notes from the other model, exactly the
format it sees mid-chat in the kill test. Compared with the receiver reading everything itself.
If this is bad, fix the translator before the kill test.

(v1 asked the FIRST question with no example before it; the 1.7B then answered "____" even
when reading everything itself, so its scores were meaningless.)
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from killtest.data import load_coqa, tokenize_session  # noqa: E402
from killtest.load import load_json, load_pair, save_json  # noqa: E402
from killtest.mapper import Mapper  # noqa: E402
from killtest.runner import single_handoff  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=50, help="number of stories")
    ap.add_argument("--devices")
    ap.add_argument("--coqa-file", help="local JSON copy of CoQA (see scripts/download_data.py)")
    ap.add_argument("--mapper-dtype", default="float32", choices=["float32", "bfloat16"],
                    help="bfloat16 halves the translators' memory (use it on small GPUs)")
    ap.add_argument("--mapper-device", help="put both translators here, e.g. 'cuda' (default: next to the receiving model)")
    ap.add_argument("--question", type=int, default=3, help="which question to ask; the ones before it are context")
    ap.add_argument("--native-prefix", type=int, default=4,
                    help="the receiver computes its own notes for this many first tokens (0 = translate them too)")
    a = ap.parse_args()

    cfg = load_json(os.path.join(a.run, "run_config.json"))
    models, tok = load_pair(cfg["small"], cfg["large"], a.devices or cfg.get("devices"))
    dt = getattr(torch, a.mapper_dtype)
    qi = a.question - 1
    stories = [s for s in load_coqa("validation", a.coqa_file) if len(s["questions"]) > qi][-a.n:]
    report = {}
    for src, tgt in (("S", "L"), ("L", "S")):
        mp = Mapper.load(os.path.join(a.run, f"mapper_{src}2{tgt}.pt"), models[src].config, models[tgt].config)
        mp = mp.to(a.mapper_device or models[tgt].device, dt)
        rows = []
        for s in stories:
            # same text and tokenisation as the start of a kill-test chat
            turns = [dict(new_story=(i == 0), story=s["story"] if i == 0 else None,
                          question=s["questions"][i].strip(), gold=s["answers"][i].strip()) for i in range(qi + 1)]
            segs = tokenize_session({"turns": turns}, tok)
            ctx = sum((g["ids"] for g in segs[:-1]), []) + segs[-1]["ids"][:segs[-1]["q_start"]]
            q = segs[-1]["ids"][segs[-1]["q_start"]:]
            rows.append(single_handoff(models[src], models[tgt], mp, ctx, q, tok, turns[-1]["gold"],
                                       native_prefix=a.native_prefix))
        nf, tf = np.mean([r["native_f1"] for r in rows]), np.mean([r["translated_f1"] for r in rows])
        retention = tf / nf if nf >= 0.2 else None  # dividing by a near-zero score gives nonsense
        report[f"{src}2{tgt}"] = dict(native_f1=nf, translated_f1=tf, retention=retention,
                                      agree_f1=np.mean([r["agree_f1"] for r in rows]),
                                      mean_kl=np.mean([r["kl"] for r in rows]),
                                      top1_agree=np.mean([r["top1_agree"] for r in rows]),
                                      question=a.question, native_prefix=a.native_prefix, examples=rows[:5])
        r = report[f"{src}2{tgt}"]
        ret = f"{retention:.0%}" if retention is not None else "n/a (native F1 too low to compare)"
        print(f"\n{src} -> {tgt}: F1 native {nf:.3f} | translated {tf:.3f} | retention {ret} | "
              f"same first token {r['top1_agree']:.0%} | KL {r['mean_kl']:.3f}")
    save_json(report, os.path.join(a.run, "handoff_report.json"))
    print("\nRough guide: Heo et al. kept 73-98% of accuracy on their good pairs (different benchmarks).\n"
          "If retention here is far below ~70%, check the translator before running the kill test.\n"
          f"Next: python scripts/run_kill_test.py --run {a.run} --results results_v2.jsonl")


if __name__ == "__main__":
    main()
