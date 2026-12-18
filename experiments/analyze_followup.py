#!/usr/bin/env python3
"""Post-review analyses (2026-11-12) -> results/analysis_followup.json. Every number added to the paper after the
simulated review comes from this file.

1. per_template   : external-trap accuracy and the L1-L3 gap per external template on the main grid, with an
                    interval that resamples templates (5 clusters) rather than tasks.
2. hit_rate       : cents per correct episode when the append-only layouts' HISTORY is served from cache at a
                    counterfactual rate h (0.5, 0.75, 0.9, 1.0) instead of the observed rate, at the billed
                    cache-read price (0.1x) and at the published per-token prices; plus the break-even h at which
                    L1 matches L3, and a variant in which question turns are cached like tool turns.
3. source_format  : the source x format 2x2 (results/followup/, direct Google route), per variant and layout.
4. pruners        : L5 (deployable parsed dedup) and L6 (oracle without marker) against L1 and L3 on the same route.
Usage: python3 analyze_followup.py"""

import glob
import json
import os
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
FU = ROOT / "results" / "followup"
A = json.load(open(ROOT / "results" / "analysis.json"))
PRICES = A["prices_per_mtok_2026-10-10"]  # model -> [input, cached read, cache write, output] USD per million tokens
RNG = np.random.default_rng(20261112)
EXT_TEMPLATES = {("inventory", "T1"), ("inventory", "T3"), ("calendar", "T1"), ("ticketing", "T1"), ("ticketing", "T2")}


def r4(x):
    return None if x is None else round(float(x), 4)


def load(path):
    rows = []
    for f in sorted(glob.glob(str(path))):
        for line in open(f):
            r = json.loads(line)
            rows.append(r)
    return rows


def main_rows(model):
    return [r for r in load(RAW / f"google_{model.split('/')[1]}.jsonl") if r["battery"] == "none" and r.get("rep", 0) == 0 and r["phrasing"] == 1]


def ext_trap_acc(r):
    qs = [s for s in r["steps"] if s["kind"] == "question" and s.get("trap") and s.get("trap_kind") in ("external", "own")]
    return (sum(s["correct"] for s in qs), len(qs)) if qs else (0, 0)


def boot(vals, n=10000):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return [None, None]
    idx = RNG.integers(0, len(vals), size=(n, len(vals)))
    m = vals[idx].mean(1)
    return [r4(np.percentile(m, 2.5)), r4(np.percentile(m, 97.5))]


def signflip(d, n=20000):
    d = np.asarray(d, float)
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    s = RNG.choice([-1, 1], size=(n, len(d)))
    obs = abs(d.mean())
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


# ---------------------------------------------------------------- 1. per-template external gap (main grid)
def per_template(model):
    R = main_rows(model)
    out = {}
    by = {}
    for r in R:
        key = (r["domain"], r["template"])
        if key not in EXT_TEMPLATES:
            continue
        c, n = ext_trap_acc(r)
        if n:
            by.setdefault(key, {}).setdefault(r["layout"], {})[r["task_id"]] = (c, n)
    gaps = []
    for (d, t), lay in sorted(by.items()):
        cell = {}
        for L, tasks in lay.items():
            c = sum(v[0] for v in tasks.values()); n = sum(v[1] for v in tasks.values())
            cell[L] = {"acc": r4(c / n), "n_questions": n, "n_tasks": len(tasks)}
        if "L1" in lay and "L3" in lay:
            common = sorted(set(lay["L1"]) & set(lay["L3"]))
            dd = [lay["L1"][k][0] / lay["L1"][k][1] - lay["L3"][k][0] / lay["L3"][k][1] for k in common]
            cell["gap_L1_minus_L3"] = r4(np.mean(dd))
            gaps.append(np.mean(dd))
        out[f"{d}-{t}"] = cell
    # template-clustered interval: resample the 5 template-level gaps
    res = {"templates": out, "mean_of_template_gaps": r4(np.mean(gaps)), "template_bootstrap_ci": boot(gaps),
           "n_templates": len(gaps), "n_templates_negative": int(sum(g < 0 for g in gaps)),
           "sign_test_p_one_sided": r4(0.5 ** len(gaps)) if all(g < 0 for g in gaps) else None}
    return res


# ---------------------------------------------------------------- 2. hit-rate sensitivity
def episode_cost(r, model, h=None, read_mult=None, q_like_tool=False):
    """Recompute an episode's cost from its token logs. h=None keeps the observed cached tokens; otherwise the
    history part of every turn after the first is cached at rate h (the static prefix keeps its observed caching).
    q_like_tool: question turns get the mean history cached share of tool turns in the same episode."""
    pin, pread, _, pout = PRICES[model]
    if read_mult is not None:
        pread = pin * read_mult
    live = [t for t in r["turns"] if not t.get("retry_discarded")]
    prefix = r.get("prefix_tokens_turn1") or (live[0]["prompt_tokens"] if live else 0)
    tool_share = []
    for t in live[1:]:
        P = t["prompt_tokens"] or 0; C = t["cached_tokens"] or 0; H = max(0, P - prefix)
        if t["kind"] == "action" and H > 0:
            tool_share.append(max(0, C - min(C, prefix)) / H)
    ts = float(np.mean(tool_share)) if tool_share else 0.0
    cost = 0.0
    for i, t in enumerate(live):
        P = t["prompt_tokens"] or 0; C = t["cached_tokens"] or 0; O = t["completion_tokens"] or 0
        if i > 0 and h is not None:
            H = max(0, P - prefix)
            C = min(P, min(C, prefix) + h * H)
        elif i > 0 and q_like_tool and t["kind"] == "question":
            H = max(0, P - prefix)
            C = min(P, min(C, prefix) + ts * H)
        cost += ((P - C) * pin + C * pread + O * pout) / 1e6
    return cost


def hit_rate(model):
    R = main_rows(model)
    lay = {}
    for r in R:
        lay.setdefault(r["layout"], []).append(r)
    succ = {L: np.mean([bool(r["episode_success"]) for r in rs]) for L, rs in lay.items()}
    out = {"price_model_check": {}, "per_correct_cents": {}, "break_even_h": {}}
    for L, rs in lay.items():
        billed = np.mean([r["cost"] for r in rs]); model_est = np.mean([episode_cost(r, model) for r in rs])
        out["price_model_check"][L] = {"billed_cents_per_episode": r4(billed * 100), "recomputed_cents_per_episode": r4(model_est * 100)}
    hs = [None, 0.5, 0.75, 0.9, 1.0]
    for L in ("L1", "L4"):
        if L not in lay:
            continue
        row = {}
        for h in hs:
            for mult in (0.1, 0.0):
                c = np.mean([episode_cost(r, model, h=h, read_mult=mult) for r in lay[L]])
                row[f"h={'observed' if h is None else h}|read={mult}x"] = r4(c / succ[L] * 100)
        cq = np.mean([episode_cost(r, model, q_like_tool=True, read_mult=0.1) for r in lay[L]])
        row["question_turns_cached_like_tool_turns|read=0.1x"] = r4(cq / succ[L] * 100)
        out["per_correct_cents"][L] = row
    for L in ("L2", "L3"):
        if L in lay:
            out["per_correct_cents"][L] = {f"h=observed|read={m}x": r4(np.mean([episode_cost(r, model, read_mult=m) for r in lay[L]]) / succ[L] * 100) for m in (0.1, 0.0)}
    # break-even h for L1 vs L3 (observed L3) at 0.1x and 0x read price
    for mult in (0.1, 0.0):
        target = np.mean([episode_cost(r, model, read_mult=mult) for r in lay["L3"]]) / succ["L3"]
        f = lambda h: np.mean([episode_cost(r, model, h=h, read_mult=mult) for r in lay["L1"]]) / succ["L1"]
        if f(1.0) > target:
            out["break_even_h"][f"read={mult}x"] = None
            out["break_even_h"][f"read={mult}x|L1_at_h1_cents"] = r4(f(1.0) * 100)
        else:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if f(mid) > target else (lo, mid)
            out["break_even_h"][f"read={mult}x"] = r4(hi)
        out["break_even_h"][f"read={mult}x|L3_cents"] = r4(target * 100)
    # observed history cached share for reference
    out["observed_history_cached_share"] = {L: A["models"][model]["layouts"][L].get("history_cache_frac", {}).get("mean") if isinstance(A["models"][model]["layouts"][L].get("history_cache_frac"), dict) else None for L in lay}
    out["success"] = {L: r4(v) for L, v in succ.items()}
    return out


# ---------------------------------------------------------------- 3/4. follow-up runs on the direct route
def followup():
    R = load(FU / "direct_*.jsonl")
    if not R:
        return None, None
    cell = {}
    for r in R:
        base = r["task_id"].split("~")[0]
        v = r.get("variant") or r["task_id"].split("~")[1]
        qs = [s for s in r["steps"] if s["kind"] == "question"]
        tr = [s for s in qs if s["trap"]]
        ne = [s for s in qs if not s["trap"]]
        cell.setdefault((v, r["layout"]), {})[base] = {"trap": np.mean([s["correct"] for s in tr]) if tr else None,
                                                        "neutral": np.mean([s["correct"] for s in ne]) if ne else None,
                                                        "n_trap": len(tr), "trap_correct": sum(s["correct"] for s in tr),
                                                        "n_trap_cur_present": sum(1 for s in tr if s["current_present"]), "trap_correct_cur_present": sum(1 for s in tr if s["current_present"] and s["correct"]),
                                                        "n_wrong_cur_missing": sum(1 for s in tr if not s["correct"] and not s["current_present"]), "n_wrong": sum(1 for s in tr if not s["correct"]),
                                                        "cost": r["cost"], "success": bool(r["episode_success"]), "template": f"{r['domain']}-{r['template']}",
                                                        "reveal_exec": np.mean([s["args_ok"] for s in r["steps"] if s["kind"] == "action" and s.get("role", "").startswith("trap_")]) if any(s["kind"] == "action" and s.get("role", "").startswith("trap_") for s in r["steps"]) else None}
    sf = {"cells": {}, "contrasts": {}, "per_template": {}}
    for (v, L), d in sorted(cell.items()):
        vals = [x["trap"] for x in d.values() if x["trap"] is not None]
        sf["cells"][f"{v}|{L}"] = {"trap_acc": r4(np.mean(vals)), "ci": boot(vals), "n_tasks": len(vals),
                                   "trap_questions": int(sum(x["n_trap"] for x in d.values())), "trap_correct": int(sum(x["trap_correct"] for x in d.values())),
                                   "neutral_acc": r4(np.mean([x["neutral"] for x in d.values() if x["neutral"] is not None])),
                                   "success": r4(np.mean([x["success"] for x in d.values()])), "cents_per_episode_est": r4(np.mean([x["cost"] for x in d.values()]) * 100),
                                   "trap_step_exec_rate": r4(np.nanmean([x["reveal_exec"] for x in d.values() if x["reveal_exec"] is not None])),
                                   "trap_acc_given_current_in_context": r4(sum(x["trap_correct_cur_present"] for x in d.values()) / max(1, sum(x["n_trap_cur_present"] for x in d.values()))),
                                   "n_trap_current_in_context": int(sum(x["n_trap_cur_present"] for x in d.values())),
                                   "n_wrong": int(sum(x["n_wrong"] for x in d.values())), "n_wrong_current_missing": int(sum(x["n_wrong_cur_missing"] for x in d.values()))}

    def paired(a, b):
        A_, B_ = cell.get(a, {}), cell.get(b, {})
        ks = sorted(k for k in set(A_) & set(B_) if A_[k]["trap"] is not None and B_[k]["trap"] is not None)
        d = [A_[k]["trap"] - B_[k]["trap"] for k in ks]
        return {"mean": r4(np.mean(d)) if d else None, "ci": boot(d), "p": r4(signflip(d)), "n": len(d)}, ks, d

    for L in ("L1", "L3"):
        sf["contrasts"][f"{L}:format_external(EL-ED)"] = paired(("EL", L), ("ED", L))[0]
        sf["contrasts"][f"{L}:format_own(OL-OD)"] = paired(("OL", L), ("OD", L))[0]
        sf["contrasts"][f"{L}:source_listing(EL-OL)"] = paired(("EL", L), ("OL", L))[0]
        sf["contrasts"][f"{L}:source_dedicated(ED-OD)"] = paired(("ED", L), ("OD", L))[0]
        # interaction: (EL-ED) - (OL-OD)
        a, ka, da = paired(("EL", L), ("ED", L)); b, kb, db = paired(("OL", L), ("OD", L))
        ks = sorted(set(ka) & set(kb))
        if ks:
            dd = [cell[("EL", L)][k]["trap"] - cell[("ED", L)][k]["trap"] - (cell[("OL", L)][k]["trap"] - cell[("OD", L)][k]["trap"]) for k in ks]
            sf["contrasts"][f"{L}:interaction"] = {"mean": r4(np.mean(dd)), "ci": boot(dd), "p": r4(signflip(dd)), "n": len(dd)}
    for v in ("EL", "ED", "OD", "OL"):
        sf["contrasts"][f"{v}:L1-L3"] = paired((v, "L1"), (v, "L3"))[0]
    # per template, L1, each variant
    for v in ("EL", "ED", "OD", "OL"):
        for L in ("L1", "L3"):
            d = cell.get((v, L), {})
            bt = {}
            for k, x in d.items():
                bt.setdefault(x["template"], []).append(x)
            for tpl, xs in bt.items():
                c = sum(x["trap_correct"] for x in xs); n = sum(x["n_trap"] for x in xs)
                sf["per_template"].setdefault(tpl, {})[f"{v}|{L}"] = r4(c / n) if n else None
    # template-clustered interval for the format effect under L1 (EL-ED) and the source effect (EL-OL)
    for name, (a, b) in {"L1:format_external(EL-ED)": (("EL", "L1"), ("ED", "L1")), "L1:source_listing(EL-OL)": (("EL", "L1"), ("OL", "L1")),
                         "L1:format_own(OL-OD)": (("OL", "L1"), ("OD", "L1")), "L1:source_dedicated(ED-OD)": (("ED", "L1"), ("OD", "L1"))}.items():
        _, ks, d = paired(a, b)
        bt = {}
        for k, x in zip(ks, d):
            bt.setdefault(cell[a][k]["template"], []).append(x)
        tg = [np.mean(v) for v in bt.values()]
        sf["contrasts"][name]["template_means"] = {t: r4(np.mean(v)) for t, v in bt.items()}
        sf["contrasts"][name]["template_bootstrap_ci"] = boot(tg)
    pr = {}
    for L in ("L1", "L3", "L5", "L6"):
        if ("EL", L) in cell:
            pr[L] = sf["cells"].get(f"EL|{L}")
    for a, b in (("L5", "L1"), ("L5", "L3"), ("L6", "L3"), ("L6", "L1")):
        if ("EL", a) in cell and ("EL", b) in cell:
            pr[f"{a}-{b}"] = paired(("EL", a), ("EL", b))[0]
    if ("EL", "L5") in cell and ("EL", "L1") in cell and ("EL", "L3") in cell:
        g = pr["L5-L1"]["mean"]; full = -pr.get("L1-L3", paired(("EL", "L1"), ("EL", "L3"))[0])["mean"] if False else (sf["cells"]["EL|L3"]["trap_acc"] - sf["cells"]["EL|L1"]["trap_acc"])
        pr["L5_recovery_of_L1_to_L3_gap"] = r4(g / full) if full else None
    spend = json.load(open(ROOT / "results" / "spend_followup.json")) if (ROOT / "results" / "spend_followup.json").exists() else None
    return sf, {"cells": pr, "spend_followup_est_usd": r4(spend["total_usd"]) if spend else None, "n_episodes": len(R)}


def error_sources():
    """Where do wrong trap answers given with the current value in context come from? Counts whether the wrong value
    appears in an earlier user instruction or tool-call argument (the agent's own words), only in a tool result, or nowhere."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    import env
    out = {}
    for r in load(FU / "direct_*.jsonl"):
        v = r["task_id"].split("~")[1]
        for s in r["steps"]:
            if s["kind"] != "question" or not s["trap"] or s["correct"] or not s["current_present"]:
                continue
            ans = str(env.canon(s["answer"])).lower()
            in_own = in_tool = False
            for b in r["transcript"]:
                if b["step"] >= s["step"]:
                    break
                if ans in (b["user"] or "").lower() or any(ans in tc["arguments"].lower() for tc in b["assistant"]["tool_calls"]):
                    in_own = True
                if any(ans in t["content"].lower() for t in b["tool_results"]):
                    in_tool = True
            k = "own_instruction_or_call" if in_own else ("tool_result_only" if in_tool else "nowhere")
            d = out.setdefault(f"{v}|{r['layout']}", {"own_instruction_or_call": 0, "tool_result_only": 0, "nowhere": 0})
            d[k] += 1
    return out


def main():
    out = {"generated_by": "experiments/analyze_followup.py", "date": "2026-11-12"}
    out["per_template"] = {m: per_template(m) for m in ("google/gemini-3.1-flash-lite", "google/gemini-2.5-flash", "google/gemini-3.6-flash")}
    out["hit_rate"] = {m: hit_rate(m) for m in ("google/gemini-3.1-flash-lite", "google/gemini-2.5-flash", "google/gemini-3.6-flash")}
    sf, pr = followup()
    out["source_format"] = sf
    out["pruners"] = pr
    out["error_sources_in_context"] = error_sources()
    json.dump(out, open(ROOT / "results" / "analysis_followup.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("per_template",)}, indent=1)[:3000])
    print(json.dumps(out["hit_rate"]["google/gemini-3.1-flash-lite"], indent=1))


if __name__ == "__main__":
    main()
