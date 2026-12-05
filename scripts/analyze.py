"""Step 4: plots + drop / pivot / go.

    python scripts/analyze.py --run runs/4b-8b

Uses thresholds.json (agree on it BEFORE looking at results). Writes <run>/analysis[_<tag>]/.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from killtest.analysis import NAMES, analyze, load_records  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", default="results.jsonl", help="results file name inside the run folder")
    ap.add_argument("--out", help="output folder (default: <run>/analysis, or analysis_<tag> for results_<tag>.jsonl)")
    ap.add_argument("--thresholds", default=os.path.join(os.path.dirname(__file__), "..", "thresholds.json"))
    a = ap.parse_args()

    with open(a.thresholds) as f:
        thr = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    recs = load_records(os.path.join(a.run, a.results))
    tag = os.path.splitext(a.results)[0].removeprefix("results").lstrip("_")
    out = a.out or os.path.join(a.run, f"analysis_{tag}" if tag else "analysis")
    res = analyze(recs, thr, outdir=out)
    thr = res["thresholds"]  # file values merged with defaults
    ci = lambda d, fmt="+.1f": f"{d['mean']:{fmt}} (95% CI {d['ci'][0]:{fmt}} to {d['ci'][1]:{fmt}})"

    print(f"{res['n_sessions']} chats, {min(res['turns_per_session'])}-{max(res['turns_per_session'])} turns each\n")
    for c in res["conditions"]:
        r = res[c]
        print(f"{NAMES[c]}:")
        print(f"  average drift over the chat: F1 {ci(r['mean_f1_drift_pp'])} pp, KL {ci(r['mean_kl'], '.3f')}")
        print(f"  growth, turns {thr['growth_late_from_turn']}+ minus 1-{thr['growth_early_turns']} (paired): "
              f"F1 {ci(r['growth']['f1_pp'])} pp, KL {ci(r['growth']['kl'], '+.3f')}")
        if r.get("refreshes_per_chat"):
            print(f"  re-reads per chat: {r['refreshes_per_chat']:.1f} ({r['reread_tokens_per_chat']:,.0f} tokens)")
        print(f"  do chats differ? p = {r['sessions_differ_p']:.3f} | warning sign rho = {r['signal_spearman']:.2f} "
              f"(oracle {r['oracle_signal_spearman']:.2f})\n")
    for name, comp in res["comparisons"].items():
        print(f"{name}: {comp['meaning']}")
        print(f"  F1 {ci(comp['f1_pp'])} pp, KL {ci(comp['kl'], '+.3f')}")
        verdict = lambda d: "real" if d["ci"][0] > 0 or d["ci"][1] < 0 else "not proven"  # CI excludes 0?
        print(f"  -> F1 difference: {verdict(comp['f1_pp'])}; KL difference: {verdict(comp['kl'])}\n")
    if "nv" in res and "sw" in res and res["nv"]["late_kl"] <= res["sw"]["late_kl"]:
        print("[check] naive re-translation is NOT worse than segment-wise. Prior work says it should be;"
              " double-check the setup before trusting the decision.\n")
    print(f"DECISION (long-chat refresh idea): {res['decision']}\n  {res['reason']}\n\nplots + summary.json in {out}")


if __name__ == "__main__":
    main()
