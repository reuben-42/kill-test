"""Turn the per-turn results into plots, comparisons and a drop / pivot / go decision."""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

from .metrics import bootstrap_mean_ci, sessions_differ_pvalue, spearman

DEFAULT_THRESHOLDS = {
    "late_start_turn": 50,        # "late" for reporting drift level (1-indexed)
    "growth_early_turns": 10,     # paired growth test: turns 1..10 ...
    "growth_late_from_turn": 41,  # ... vs turns 41 onwards, per chat
    "sessions_differ_p": 0.05,    # permutation p-value below this => chats drift differently
    "signal_window": 5,           # baseline = mean surprise over this many earlier turns (same model)
    "signal_horizon": 3,          # signal at turn t is compared with drift over turns t+1..t+h
    "min_signal_spearman": 0.3,   # rank correlation needed to say the warning sign works
}
ORDER = ("sw_nofix", "sw", "sw_timer", "sw_doc", "nv")
NAMES = {"sw_nofix": "segment-wise, translated positions 0-3", "sw": "segment-wise",
         "sw_timer": "segment-wise + timer refresh", "sw_doc": "segment-wise + re-read after a long page",
         "nv": "naive re-translation"}


def load_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def by_session(records):
    s = defaultdict(list)
    for r in records:
        s[r["session_id"]].append(r)
    return [sorted(v, key=lambda r: r["turn"]) for _, v in sorted(s.items())]


def conditions_in(records):
    return [c for c in ORDER if f"{c}_f1" in records[0]]


def _f1_drift(r, c):
    return (r["prefill_f1"] - r[f"{c}_f1"]) * 100


def _signals(turns, cond, window):
    """Deployable signal: surprise on the new question minus this model's recent average."""
    out, hist = [], defaultdict(list)
    for r in turns:
        s = r.get(f"{cond}_surprise_q", np.nan)
        prev = hist[r["answerer"]][-window:]
        out.append(s - np.mean(prev) if prev else np.nan)
        if not np.isnan(s):
            hist[r["answerer"]].append(s)
    return np.array(out)


def _ci(values):
    v = np.asarray(values, float)
    if not len(v[~np.isnan(v)]):
        return {"mean": float("nan"), "ci": [float("nan"), float("nan")]}
    m, lo, hi = bootstrap_mean_ci(v)
    return {"mean": m, "ci": [lo, hi]}


def paired_growth(sessions, cond, thr):
    """Per chat: mean drift late minus mean drift early, for F1 (pp) and KL."""
    e_n, l0 = thr["growth_early_turns"], thr["growth_late_from_turn"] - 1
    f, k = [], []
    for s in sessions:
        early, late = [r for r in s if r["turn"] < e_n], [r for r in s if r["turn"] >= l0]
        if early and late:
            f.append(np.mean([_f1_drift(r, cond) for r in late]) - np.mean([_f1_drift(r, cond) for r in early]))
            k.append(np.mean([r[f"{cond}_kl"] for r in late]) - np.mean([r[f"{cond}_kl"] for r in early]))
    return {"f1_pp": _ci(f), "kl": _ci(k), "n_chats": len(f)}


def paired_difference(sessions, a, b):
    """Per chat: mean drift of condition a minus condition b (positive = b is better)."""
    f = [np.mean([_f1_drift(r, a) - _f1_drift(r, b) for r in s]) for s in sessions]
    k = [np.mean([r[f"{a}_kl"] - r[f"{b}_kl"] for r in s]) for s in sessions]
    return {"f1_pp": _ci(f), "kl": _ci(k)}


def analyze(records, thr=None, outdir=None, make_plots=True):
    thr = {**DEFAULT_THRESHOLDS, **(thr or {})}
    sessions = by_session(records)
    late0 = thr["late_start_turn"] - 1  # 0-indexed
    conds = conditions_in(records)
    res = {"thresholds": thr, "n_sessions": len(sessions), "conditions": conds,
           "turns_per_session": [len(s) for s in sessions]}

    for cond in conds:
        late_f1, late_kl, kl_late_lists = [], [], []
        for s in sessions:
            late = [r for r in s if r["turn"] >= late0]
            if not late:
                continue
            late_f1.append(np.mean([_f1_drift(r, cond) for r in late]))
            late_kl.append(np.mean([r[f"{cond}_kl"] for r in late]))
            kl_late_lists.append([r[f"{cond}_kl"] for r in late])
        if not late_f1:
            raise ValueError(f"no session reaches turn {thr['late_start_turn']}; lower late_start_turn")
        m, lo, hi = bootstrap_mean_ci(late_f1)
        res[cond] = dict(
            mean_f1_drift_pp=_ci([np.mean([_f1_drift(r, cond) for r in s]) for s in sessions]),
            mean_kl=_ci([np.mean([r[f"{cond}_kl"] for r in s]) for s in sessions]),
            late_f1_drift_pp=m, late_f1_drift_ci=[lo, hi],
            early_f1_drift_pp=float(np.mean([np.mean([_f1_drift(r, cond) for r in s[:10]]) for s in sessions])),
            late_kl=float(np.mean(late_kl)),
            early_kl=float(np.mean([np.mean([r[f"{cond}_kl"] for r in s[:10]]) for s in sessions])),
            growth=paired_growth(sessions, cond, thr),
            sessions_differ_p=sessions_differ_pvalue(kl_late_lists))
        if f"{cond}_refreshed" in records[0]:
            res[cond]["refreshes_per_chat"] = float(np.mean([sum(r[f"{cond}_refreshed"] for r in s) for s in sessions]))
            res[cond]["reread_tokens_per_chat"] = float(np.mean([sum(r[f"{cond}_reread_tokens"] for r in s)
                                                                 for s in sessions]))
        # warning-sign test: signal now vs drift (KL) over the next few turns
        sig, sig_or, fut = [], [], []
        h = thr["signal_horizon"]
        for s in sessions:
            dep = _signals(s, cond, thr["signal_window"])
            kl = np.array([r[f"{cond}_kl"] for r in s])
            for i, r in enumerate(s[:-h]):
                sig.append(dep[i])
                sig_or.append(r[f"{cond}_surprise_q"] - r["prefill_surprise_q"])
                fut.append(kl[i + 1:i + 1 + h].mean())
        res[cond]["signal_spearman"] = spearman(sig, fut)
        res[cond]["oracle_signal_spearman"] = spearman(sig_or, fut)
        res[cond]["late_kl_by_answerer"] = {
            a: float(np.mean([r[f"{cond}_kl"] for s in sessions for r in s if r["turn"] >= late0 and r["answerer"] == a]
                             or [np.nan])) for a in ("S", "L")}

    # comparisons the new run was designed for (positive = the second condition is better)
    res["comparisons"] = {}
    if "sw_nofix" in conds and "sw" in conds:
        res["comparisons"]["prefix_fix"] = dict(paired_difference(sessions, "sw_nofix", "sw"),
                                                meaning="no fix minus fix: positive = computing positions 0-3 natively helps")
    if "sw_timer" in conds and "sw_doc" in conds:
        res["comparisons"]["doc_vs_timer"] = dict(paired_difference(sessions, "sw_timer", "sw_doc"),
                                                  meaning="timer minus doc: positive = re-reading after a long page is better")

    res["decision"], res["reason"] = decide(res, thr)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "summary.json"), "w") as f:
            json.dump(res, f, indent=2)
        if make_plots:
            plot(sessions, res, thr, outdir)
    return res


def decide(res, thr):
    """Decision about the long-chat refresh idea, based on plain segment-wise."""
    sw = res.get("sw")
    if sw is None:
        return "N/A", "segment-wise condition was not run"
    g = sw["growth"]["f1_pp"]
    if g["ci"][0] <= 0:
        return "DROP", (f"no proven build-up: segment-wise drift late minus early is {g['mean']:+.1f} pp "
                        f"(95% CI {g['ci'][0]:+.1f} to {g['ci'][1]:+.1f}, includes 0)")
    if sw["sessions_differ_p"] >= thr["sessions_differ_p"]:
        return "PIVOT", (f"drift builds up but chats don't differ (p = {sw['sessions_differ_p']:.3f}): "
                         "a fixed refresh schedule is enough")
    if not (sw["signal_spearman"] >= thr["min_signal_spearman"]):
        return "PIVOT (signal)", (f"drift builds up and differs by chat, but the warning sign doesn't track it "
                                  f"(rho = {sw['signal_spearman']:.2f})")
    return "GO", (f"drift builds up ({g['mean']:+.1f} pp), differs by chat (p = {sw['sessions_differ_p']:.3f}), "
                  f"and the warning sign tracks it (rho = {sw['signal_spearman']:.2f})")


def plot(sessions, res, thr, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"sw": "tab:blue", "nv": "tab:red", "sw_nofix": "tab:gray", "sw_timer": "tab:orange",
              "sw_doc": "tab:green"}
    conds = [c for c in ("sw", "nv") if c in res]
    max_t = max(len(s) for s in sessions)

    def mean_by_turn(fn, who=None):
        out = []
        for t in range(max_t):
            v = [fn(s[t]) for s in sessions if t < len(s) and (who is None or s[t]["answerer"] == who)]
            out.append(np.mean(v) if v else np.nan)
        return np.array(out)

    # 1) drift vs turn: faint line per chat + bold mean
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (label, fn) in zip(axes, [("F1 drift vs. always re-reading (pp)", lambda c: lambda r: _f1_drift(r, c)),
                                      ("KL at the answer (nats)", lambda c: lambda r: r[f"{c}_kl"])]):
        for c in conds:
            f = fn(c)
            for s in sessions:
                ax.plot([r["turn"] + 1 for r in s], [f(r) for r in s], color=colors[c], alpha=0.12, lw=0.8)
            m = mean_by_turn(f)
            sm = np.array([np.nanmean(m[max(0, i - 2):i + 3]) for i in range(len(m))])  # 5-turn average
            ax.plot(np.arange(1, max_t + 1), sm, color=colors[c], lw=2.2, label=f"{NAMES[c]} (5-turn avg)")
        ax.axvline(thr["late_start_turn"], color="gray", ls="--", lw=1)
        ax.set_xlabel("turn"); ax.set_title(label); ax.axhline(0, color="black", lw=0.6)
    axes[0].legend(frameon=False)
    fig.suptitle("Does translation error build up over a long chat?")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig1_drift_vs_turn.png"), dpi=150); plt.close(fig)

    # 2) KL by who answered
    fig, ax = plt.subplots(figsize=(7, 4))
    for who, ls in (("S", "-"), ("L", "--")):
        for c in conds:
            m = mean_by_turn(lambda r, c=c: r[f"{c}_kl"], who)
            ok = ~np.isnan(m)
            ax.plot(np.arange(1, max_t + 1)[ok], m[ok], ls=ls, color=colors[c],
                    label=f"{NAMES[c]}, {'small' if who == 'S' else 'large'} model answering")
    ax.set_xlabel("turn"); ax.set_ylabel("KL at the answer (nats)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Where does drift show up?")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig2_by_answerer.png"), dpi=150); plt.close(fig)

    # 3) warning sign vs upcoming drift (segment-wise)
    if "sw" in res:
        sig, fut = [], []
        h = thr["signal_horizon"]
        for s in sessions:
            dep = _signals(s, "sw", thr["signal_window"])
            kl = np.array([r["sw_kl"] for r in s])
            for i in range(len(s) - h):
                sig.append(dep[i]); fut.append(kl[i + 1:i + 1 + h].mean())
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(sig, fut, s=8, alpha=0.4, color=colors["sw"])
        ax.set_xlabel("surprise on the new question minus recent average (nats)")
        ax.set_ylabel(f"KL over the next {h} turns (nats)")
        ax.set_title(f"Does surprise warn us early? Spearman rho = {res['sw']['signal_spearman']:.2f}")
        fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig3_signal.png"), dpi=150); plt.close(fig)

    # 4) segment-wise variants side by side: average drift over the whole chat, with 95% CIs
    sw_family = [c for c in ("sw_nofix", "sw", "sw_timer", "sw_doc") if c in res]
    if len(sw_family) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        labels = {"sw_nofix": "segment-wise\n(positions 0-3\ntranslated)", "sw": "segment-wise",
                  "sw_timer": "segment-wise\n+ timer refresh", "sw_doc": "segment-wise\n+ re-read after\na long page"}
        for ax, key, label in ((axes[0], "mean_f1_drift_pp", "F1 drift vs. always re-reading (pp)"),
                               (axes[1], "mean_kl", "KL at the answer (nats)")):
            means = [res[c][key]["mean"] for c in sw_family]
            err = np.array([[res[c][key]["mean"] - res[c][key]["ci"][0], res[c][key]["ci"][1] - res[c][key]["mean"]]
                            for c in sw_family]).T
            ax.bar(range(len(sw_family)), means, yerr=err, capsize=4, color=[colors[c] for c in sw_family])
            ax.set_xticks(range(len(sw_family)))
            ax.set_xticklabels([labels[c] for c in sw_family], fontsize=8)
            ax.set_title(label); ax.axhline(0, color="black", lw=0.6)
        notes = [f"{labels[c].splitlines()[-1].strip()}: {res[c]['refreshes_per_chat']:.1f} re-reads, "
                 f"{res[c]['reread_tokens_per_chat'] / 1000:.1f}k tokens re-read per chat"
                 for c in sw_family if "refreshes_per_chat" in res[c] and res[c]["refreshes_per_chat"] > 0]
        fig.suptitle("Segment-wise variants: average drift over the whole chat (error bars = 95% CI)")
        if notes:
            fig.text(0.5, 0.01, "   |   ".join(notes), ha="center", fontsize=8, color="dimgray")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(outdir, "fig4_variants.png"), dpi=150); plt.close(fig)
