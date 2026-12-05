"""Play one long chat several ways, side by side, turn by turn.

Every condition is a combination of three settings:

  method   prefill : the answering model always has its OWN notes on the whole chat
                     (same result as re-reading everything; we catch it up incrementally).
           sw      : segment-wise. Each model keeps its own notes. A page read by the other
                     model is translated ONCE, from that model's own notes, then kept.
           nv      : naive re-translation. One set of notes; at every handoff the WHOLE thing
                     is translated into the next model's format (already-translated pages too).
  fix      the RECEIVER (the model about to answer) uses its own notes for the first
           `native_prefix` tokens (positions 0..3 by default) instead of translated ones.
           Those first tokens act as "attention sinks": every later word looks back at them.
  refresh  doc   : re-read the whole chat instead of receiving a translated long page
                   (>= doc_tokens tokens, i.e. a story).
           timer : re-read the whole chat on fixed turns, as many times per chat as `doc` does.

The answering model always reads the new message (story / question) itself.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .kv import KV, forward
from .metrics import f1

CONDITIONS = {
    "prefill": dict(method="prefill"),
    "sw_nofix": dict(method="sw", fix=False, refresh=None),  # last run's segment-wise, as a control
    "sw": dict(method="sw", fix=True, refresh=None),
    "nv": dict(method="nv", fix=True),
    "sw_doc": dict(method="sw", fix=True, refresh="doc"),
    "sw_timer": dict(method="sw", fix=True, refresh="timer"),
}
DEFAULT_CONDITIONS = tuple(CONDITIONS)


def _surprise(logits, ids, start):
    """Mean negative log-prob of ids[j] for j >= max(start, 1), using in-segment logits."""
    js = list(range(max(start, 1), len(ids)))
    if not js:
        return float("nan")
    lp = F.log_softmax(logits[[j - 1 for j in js]], dim=-1)
    tgt = torch.tensor([ids[j] for j in js], device=lp.device)
    return float(-lp.gather(1, tgt[:, None]).mean())


def _measure(logits, seg, q_start):
    """Everything we need from a forward pass, so the big [tokens x vocab] logits can be freed."""
    return dict(last=logits[-1].clone(), surprise_q=_surprise(logits, seg, q_start), surprise_seg=_surprise(logits, seg, 0))


@torch.no_grad()
def _greedy(model, kv, last_logits, tok, max_new):
    out, nxt = [], int(last_logits.argmax())
    for _ in range(max_new):
        if tok.eos_token_id is not None and nxt == tok.eos_token_id:
            break
        out.append(nxt)
        if "\n" in tok.decode(out):
            break
        logits, kv = forward(model, torch.tensor([[nxt]]), kv)
        nxt = int(logits[-1].argmax())
    return tok.decode(out).split("\n")[0].strip()


def patch_prefix(kv: KV, prefix: KV) -> KV:
    """Replace positions [0, len(prefix)) of `kv` with the receiver's own notes `prefix`."""
    n = len(prefix)
    if n == 0 or len(kv) < n:
        return kv
    join = lambda p, x: torch.cat([p.to(device=x.device, dtype=x.dtype), x[:, :, n:]], dim=2)
    return KV([join(p, x) for p, x in zip(prefix.k, kv.k)], [join(p, x) for p, x in zip(prefix.v, kv.v)])


def plan_refreshes(segs, order, doc_tokens):
    """Turns where the document rule fires, and evenly spaced timer turns with the same count."""
    last, doc = {m: 0 for m in set(order)}, []
    for t, m in enumerate(order):
        if any(len(segs[j]["ids"]) >= doc_tokens for j in range(last[m], t)):
            doc.append(t)
        last[m] = t + 1
    n, T = len(doc), len(order)
    timer = sorted({max(1, round(T * k / (n + 1))) for k in range(1, n + 1)})
    return doc, timer


@torch.no_grad()
def single_handoff(src_model, tgt_model, mapper, context_ids, question_ids, tok, true_answer, max_new=24,
                   native_prefix=4):
    """Sanity check: the receiver reads the question itself, but the context comes as translated notes."""
    ctx, q = torch.tensor([context_ids]), torch.tensor([question_ids])
    _, kv_native = forward(tgt_model, ctx, KV(), want_logits=False)
    lg_n, kv_n = forward(tgt_model, q, kv_native)
    _, kv_src = forward(src_model, ctx, KV(), want_logits=False)
    kv_tr = mapper.translate(kv_src, 0, out_dtype=tgt_model.dtype).to(tgt_model.device)
    kv_tr = patch_prefix(kv_tr, kv_native.slice(0, native_prefix))
    lg_t, kv_t = forward(tgt_model, q, kv_tr)
    a_n, a_t = _greedy(tgt_model, kv_n, lg_n[-1], tok, max_new), _greedy(tgt_model, kv_t, lg_t[-1], tok, max_new)
    lp_n, lp_t = F.log_softmax(lg_n[-1], -1), F.log_softmax(lg_t[-1], -1)
    return dict(native_answer=a_n, translated_answer=a_t, true_answer=true_answer,
                native_f1=f1(a_n, true_answer), translated_f1=f1(a_t, true_answer), agree_f1=f1(a_t, a_n),
                kl=float((lp_n.exp() * (lp_n - lp_t)).sum()), top1_agree=bool(lp_n.argmax() == lp_t.argmax()))


@torch.no_grad()
def run_session(agents: dict, mappers: dict, session: dict, segs: list, order: list, tok,
                max_new: int = 24, conditions=DEFAULT_CONDITIONS, native_prefix: int = 4, doc_tokens: int = 100):
    """agents: name -> model.  mappers: (src_name, tgt_name) -> Mapper.  order[t]: who answers turn t.

    Yields one record per turn.
    """
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown conditions {sorted(unknown)}; choose from {list(CONDITIONS)}")
    conditions = ["prefill"] + [c for c in conditions if c != "prefill"]  # others are compared with prefill
    starts, pos = [], 0
    for s in segs:
        starts.append(pos); pos += len(s["ids"])
    ends = [s + len(g["ids"]) for s, g in zip(starts, segs)]
    doc_turns, timer_turns = plan_refreshes(segs, order, doc_tokens)
    refresh_turns = {"doc": set(doc_turns), "timer": set(timer_turns), None: set()}

    native = {n: KV() for n in agents}; native_done = {n: 0 for n in agents}
    own = {c: {n: KV() for n in agents} for c in conditions if CONDITIONS[c]["method"] == "sw"}
    own_done = {c: {n: 0 for n in agents} for c in own}
    shared = {c: KV() for c in conditions if CONDITIONS[c]["method"] == "nv"}
    shared_fmt = {c: None for c in shared}

    for t, turn in enumerate(session["turns"]):
        M = order[t]
        model = agents[M]
        seg = segs[t]["ids"]
        seg_ids = torch.tensor([seg])
        rec = dict(session_id=session["session_id"], turn=t, answerer=M, story_pos=turn["story_pos"],
                   new_story=turn["new_story"], true_answer=turn["gold"], hist_len=starts[t], seg_len=len(seg),
                   doc_refresh_turn=t in refresh_turns["doc"], timer_refresh_turn=t in refresh_turns["timer"])
        results = {}

        # --- prefill: catch the model up on anything it hasn't read, natively --------
        if native_done[M] < t:
            missing = torch.tensor([sum((segs[j]["ids"] for j in range(native_done[M], t)), [])])
            _, native[M] = forward(model, missing, native[M], want_logits=False)
        history = native[M]                    # the receiver's own notes on everything before this turn
        prefix = history.slice(0, native_prefix)
        logits, native[M] = forward(model, seg_ids, native[M])
        native_done[M] = t + 1
        results["prefill"] = _measure(logits, seg, segs[t]["q_start"]), native[M], {}
        del logits

        # --- segment-wise variants ---------------------------------------------------
        for c in own:
            spec = CONDITIONS[c]
            info = {"refreshed": False, "reread_tokens": 0, "translated_tokens": 0}
            if t in refresh_turns[spec["refresh"]] and starts[t] > 0:
                own[c][M] = history            # re-read everything: own notes on the whole chat
                info.update(refreshed=True, reread_tokens=starts[t])
            else:
                patched = False
                for j in range(own_done[c][M], t):
                    w = order[j]
                    assert w != M, "segment-wise: a page this model read should already be in its notes"
                    page = own[c][w].slice(starts[j], ends[j])
                    tr = mappers[(w, M)].translate(page, starts[j], out_dtype=model.dtype).to(model.device)
                    own[c][M] = own[c][M].cat(tr)
                    info["translated_tokens"] += len(page)
                    patched |= starts[j] < native_prefix
                if spec["fix"] and patched:
                    own[c][M] = patch_prefix(own[c][M], prefix)
            logits, own[c][M] = forward(model, seg_ids, own[c][M])
            own_done[c][M] = t + 1
            results[c] = _measure(logits, seg, segs[t]["q_start"]), own[c][M], info
            del logits

        # --- naive: re-translate the whole shared notebook at every handoff ----------
        for c in shared:
            info = {"translated_tokens": 0}
            if shared_fmt[c] is not None and shared_fmt[c] != M:
                info["translated_tokens"] = len(shared[c])
                shared[c] = mappers[(shared_fmt[c], M)].translate(shared[c], 0, out_dtype=model.dtype).to(model.device)
                if CONDITIONS[c]["fix"]:
                    shared[c] = patch_prefix(shared[c], prefix)
            logits, shared[c] = forward(model, seg_ids, shared[c])
            shared_fmt[c] = M
            results[c] = _measure(logits, seg, segs[t]["q_start"]), shared[c], info
            del logits

        # --- answers + measurements (prefill first, so the others compare against it) --
        lp_ref = F.log_softmax(results["prefill"][0]["last"], -1)
        for c, (meas, kv, info) in results.items():
            ans = _greedy(model, kv, meas["last"], tok, max_new)
            rec[f"{c}_answer"] = ans
            rec[f"{c}_f1"] = f1(ans, turn["gold"])
            rec[f"{c}_surprise_q"] = meas["surprise_q"]
            rec[f"{c}_surprise_seg"] = meas["surprise_seg"]
            for k, v in info.items():
                rec[f"{c}_{k}"] = v
            if c != "prefill":
                lp = F.log_softmax(meas["last"], -1)
                rec[f"{c}_kl"] = float((lp_ref.exp() * (lp_ref - lp)).sum())
                rec[f"{c}_top1_agree"] = bool(lp.argmax() == lp_ref.argmax())
                rec[f"{c}_agree_f1"] = f1(ans, rec["prefill_answer"])
        yield rec
