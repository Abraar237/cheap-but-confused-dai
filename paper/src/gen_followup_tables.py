#!/usr/bin/env python3
"""Emit the post-review tables and number macros from results/analysis_followup.json (and analysis.json for the
interaction numbers the review asked us to discuss). Writes paper/src/generated/followup_*.tex and tab_fu_*.tex.
No number in these tables or macros is typed by hand."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
F = json.load(open(ROOT / "results" / "analysis_followup.json"))
A = json.load(open(ROOT / "results" / "analysis.json"))
OUT = ROOT / "paper" / "src" / "generated"
OUT.mkdir(exist_ok=True)
FL, F25, F36 = "google/gemini-3.1-flash-lite", "google/gemini-2.5-flash", "google/gemini-3.6-flash"
LAB = {FL: "Gemini 3.1 Flash-Lite", F25: "Gemini 2.5 Flash", F36: "Gemini 3.6 Flash"}
mac = {}


def f2(x): return "--" if x is None else f"{x:.2f}"
def f3(x): return "--" if x is None else f"{x:.3f}"
def sg(x): return "--" if x is None else f"{x:+.3f}".replace("-", "$-$")
def pv(p):
    if p is None: return "--"
    return "$<$0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"
def ci(c): return "--" if not c or c[0] is None else f"[{c[0]:.3f}, {c[1]:.3f}]".replace("-", "$-$")


# ---------------------------------------------------------------- interactions the review asked about (main grid)
I = A["models"][FL]["interactions"]["trap_gap:L4-L1:x_length"]
bl = {L: A["models"][FL]["layouts"][L]["by_length"] for L in ("L1", "L4")}
mac["NoteLenSlope"] = f"{I['slope_per_call']:+.4f}".replace("-", "$-$")
mac["NoteLenP"] = pv(I["p"])
mac["NoteLThirtyLfour"] = f3(bl["L4"]["30"]["trap_acc"]); mac["NoteLThirtyLone"] = f3(bl["L1"]["30"]["trap_acc"])
mac["NoteLSixLfour"] = f3(bl["L4"]["6"]["trap_acc"]); mac["NoteLSixLone"] = f3(bl["L1"]["6"]["trap_acc"])
mac["BHthreshold"] = f"{A['bh']['effective_threshold']:.4f}"
ext = {m: A["models"][m]["layouts"] for m in (F25, FL, F36)}
for key, m in (("TwoFive", F25), ("ThreeOne", FL), ("ThreeSix", F36)):
    g = ext[m]["L3"]["by_trap_kind"]["external"]["acc"] - ext[m]["L1"]["by_trap_kind"]["external"]["acc"]
    mac[f"ExtGap{key}"] = f"{g * 100:.1f}".rstrip("0").rstrip(".")

# ---------------------------------------------------------------- per-template external gap
P = F["per_template"][FL]
gaps = {t: c["gap_L1_minus_L3"] for t, c in P["templates"].items()}
mac["PTmin"] = f"{min(gaps.values()):.2f}".replace("-", "$-$"); mac["PTmax"] = f"{max(gaps.values()):.2f}".replace("-", "$-$")
mac["PTci"] = ci(P["template_bootstrap_ci"]).replace("[", "").replace("]", "")
mac["PTneg"] = str(P["n_templates_negative"]); mac["PTn"] = str(P["n_templates"])
mac["PTmean"] = f"{P['mean_of_template_gaps']:.3f}".replace("-", "$-$")
P25 = F["per_template"][F25]
mac["PTnegTwoFive"] = str(P25["n_templates_negative"])
TPL = {"calendar-T1": "calendar start time (listing: room schedule)", "inventory-T1": "inventory quantity (listing: bin contents)",
       "inventory-T3": "below reorder threshold (listing: bin contents)", "ticketing-T1": "ticket assignee (listing: tickets by status)",
       "ticketing-T2": "ticket priority (listing: tickets by status)"}
rows = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Template & L1 & L2 & L3 & L4 & L1 $-$ L3 \\\\", "\\midrule"]
for t, c in P["templates"].items():
    rows.append(f"{t} & " + " & ".join(f2(c.get(L, {}).get("acc")) for L in ("L1", "L2", "L3", "L4")) + f" & {sg(c.get('gap_L1_minus_L3'))} \\\\")
rows += ["\\midrule", f"Mean over templates & & & & & {sg(P['mean_of_template_gaps'])} \\\\",
         f"Template bootstrap 95\\% CI & & & & & {ci(P['template_bootstrap_ci'])} \\\\", "\\bottomrule", "\\end{tabular}"]
open(OUT / "tab_fu_pertemplate.tex", "w").write("\n".join(rows) + "\n")
open(OUT / "fu_template_names.tex", "w").write("; ".join(f"\\texttt{{{t}}}: {d}" for t, d in TPL.items()) + ".\n")

# ---------------------------------------------------------------- hit-rate sensitivity
H = F["hit_rate"]
for key, m in (("ThreeOne", FL), ("TwoFive", F25), ("ThreeSix", F36)):
    be = H[m]["break_even_h"]
    mac[f"HRbe{key}"] = "none" if be["read=0.1x"] is None else f"{be['read=0.1x']:.2f}"
    mac[f"HRbeFree{key}"] = "none" if be["read=0.0x"] is None else f"{be['read=0.0x']:.2f}"
    pc = H[m]["per_correct_cents"]
    mac[f"HRlOneNine{key}"] = f2(pc["L1"]["h=0.9|read=0.1x"]); mac[f"HRlOneOne{key}"] = f2(pc["L1"]["h=1.0|read=0.1x"])
    mac[f"HRlOneObs{key}"] = f2(pc["L1"]["h=observed|read=0.1x"]); mac[f"HRlThree{key}"] = f2(pc["L3"]["h=observed|read=0.1x"])
    mac[f"HRlOneNineFree{key}"] = f2(pc["L1"]["h=0.9|read=0.0x"]); mac[f"HRlThreeFree{key}"] = f2(pc["L3"]["h=observed|read=0.0x"])
mac["HRqturn"] = f2(H[FL]["per_correct_cents"]["L1"]["question_turns_cached_like_tool_turns|read=0.1x"])
rows = ["\\begin{tabular}{lrrrrrr}", "\\toprule", " & \\multicolumn{5}{c}{L1, history hit rate $h$} & L3 \\\\", "Model & observed & 0.5 & 0.75 & 0.9 & 1.0 & observed \\\\", "\\midrule"]
for m in (F25, FL, F36):
    pc = H[m]["per_correct_cents"]
    for mult in ("0.1", "0.0"):
        lab = f"{LAB[m]}, reads {mult}$\\times$" if mult == "0.1" else f"\\quad free reads (0$\\times$)"
        vals = [pc["L1"][f"h={h}|read={mult}x"] for h in ("observed", 0.5, 0.75, 0.9, 1.0)]
        l3 = pc["L3"][f"h=observed|read={mult}x"]
        cells = [f"\\textbf{{{f2(v)}}}" if v < l3 else f2(v) for v in vals]
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {f2(l3)} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(OUT / "tab_fu_hitrate.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- source x format 2x2 and pruners
S = F.get("source_format")
if S:
    C = S["cells"]; K = S["contrasts"]
    rows = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule", "Source & New value in & L1 & L3 & Gap & $p$ \\\\", "\\midrule"]
    for v, src, fmt in (("OD", "own", "write reply"), ("OL", "own", "listing row"), ("ED", "outside", "record read"), ("EL", "outside", "listing row")):
        c1, c3 = C.get(f"{v}|L1", {}), C.get(f"{v}|L3", {})
        k = K.get(f"{v}:L1-L3", {})
        rows.append(f"{src} & {fmt} & {f3(c1.get('trap_acc'))} & {f3(c3.get('trap_acc'))} & {sg(k.get('mean'))} & {pv(k.get('p'))} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / "tab_fu_2x2.tex", "w").write("\n".join(rows) + "\n")
    for v in ("EL", "ED", "OD", "OL"):
        for L in ("L1", "L3"):
            mac[f"SF{v}{'one' if L == 'L1' else 'three'}"] = f3(C.get(f"{v}|{L}", {}).get("trap_acc"))
    names = {"L1:format_external(EL-ED)": "FmtExt", "L1:format_own(OL-OD)": "FmtOwn", "L1:source_listing(EL-OL)": "SrcList",
             "L1:source_dedicated(ED-OD)": "SrcDed", "L1:interaction": "Inter"}
    for k, nm in names.items():
        if k in K:
            mac[f"SF{nm}"] = sg(K[k]["mean"]); mac[f"SF{nm}P"] = pv(K[k]["p"]); mac[f"SF{nm}CI"] = ci(K[k]["ci"]).replace("[", "").replace("]", "")
            if "template_bootstrap_ci" in K[k]:
                mac[f"SF{nm}TCI"] = ci(K[k]["template_bootstrap_ci"]).replace("[", "").replace("]", "")
    mac["SFntasks"] = str(C.get("EL|L1", {}).get("n_tasks", "--"))
    for v in ("EL", "ED", "OD", "OL"):
        c = C.get(f"{v}|L1", {})
        mac[f"SFcond{v}"] = f3(c.get("trap_acc_given_current_in_context"))
        mac[f"SFwrong{v}"] = str(c.get("n_wrong")); mac[f"SFmiss{v}"] = str(c.get("n_wrong_current_missing"))
        mac[f"SFinctx{v}"] = str(c.get("n_wrong", 0) - c.get("n_wrong_current_missing", 0))
        mac[f"SFnctx{v}"] = str(c.get("n_trap_current_in_context")); mac[f"SFcorrctx{v}"] = str(round((c.get("trap_acc_given_current_in_context") or 0) * (c.get("n_trap_current_in_context") or 0)))
    c6 = C.get("EL|L6", {}); mac["SFinctxLsix"] = str(c6.get("n_wrong", 0) - c6.get("n_wrong_current_missing", 0)); mac["SFwrongLsix"] = str(c6.get("n_wrong"))
    mac["SFexec"] = f"{min(C[c]['trap_step_exec_rate'] for c in C if C[c].get('trap_step_exec_rate') is not None):.3f}"
    # appendix: full 2x2 with neutral, success, cost and per-template
    rows = ["\\begin{tabular}{llrrrrrr}", "\\toprule", "Variant & Layout & Trap acc. [95\\% CI] & Value in context & Neutral & Success & Cents/ep.\\ (est.) & Trap-step exec. \\\\", "\\midrule"]
    for v in ("OD", "OL", "ED", "EL"):
        for L in ("L1", "L3", "L5", "L6"):
            c = C.get(f"{v}|{L}")
            if not c:
                continue
            rows.append(f"{v} & {L} & {f3(c['trap_acc'])} {ci(c['ci'])} & {f3(c['trap_acc_given_current_in_context'])} ({c['n_trap_current_in_context']}) & {f3(c['neutral_acc'])} & {f3(c['success'])} & {f2(c['cents_per_episode_est'])} & {f3(c['trap_step_exec_rate'])} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / "tab_fu_2x2_full.tex", "w").write("\n".join(rows) + "\n")
    tp = S["per_template"]
    rows = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule", "Template & OD L1 & OL L1 & ED L1 & EL L1 & OD L3 & OL L3 & ED L3 & EL L3 \\\\", "\\midrule"]
    for t in sorted(tp):
        rows.append(f"{t} & " + " & ".join(f2(tp[t].get(f"{v}|{L}")) for L in ("L1", "L3") for v in ("OD", "OL", "ED", "EL")) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    open(OUT / "tab_fu_2x2_template.tex", "w").write("\n".join(rows) + "\n")
Pr = F.get("pruners")
if Pr and Pr.get("cells"):
    pc = Pr["cells"]
    for L in ("L1", "L3", "L5", "L6"):
        if pc.get(L):
            mac[f"PR{ {'L1': 'one', 'L3': 'three', 'L5': 'five', 'L6': 'six'}[L] }".replace(" ", "")] = f3(pc[L]["trap_acc"])
            mac[f"PRcents{ {'L1': 'one', 'L3': 'three', 'L5': 'five', 'L6': 'six'}[L] }".replace(" ", "")] = f2(pc[L]["cents_per_episode_est"])
    for a, nm in (("L5-L1", "FiveOne"), ("L5-L3", "FiveThree"), ("L6-L3", "SixThree"), ("L6-L1", "SixOne")):
        if pc.get(a):
            mac[f"PR{nm}"] = sg(pc[a]["mean"]); mac[f"PR{nm}P"] = pv(pc[a]["p"])
    if pc.get("L5_recovery_of_L1_to_L3_gap") is not None:
        mac["PRrecovery"] = f"{pc['L5_recovery_of_L1_to_L3_gap'] * 100:.0f}"
    mac["FUspend"] = f2(Pr.get("spend_followup_est_usd"))
    mac["FUepisodes"] = str(Pr.get("n_episodes"))

ES = F.get("error_sources_in_context", {})
if "EL|L6" in ES:
    mac["ESsixOwn"] = str(ES["EL|L6"]["own_instruction_or_call"]); mac["ESsixAll"] = str(sum(ES["EL|L6"].values()))
# ---------------------------------------------------------------- break-even bootstrap (camera-ready, reviewer request)
BC = ROOT / "results" / "breakeven_ci.json"
if BC.exists():
    B = json.load(open(BC))
    for key, m in (("ThreeOne", FL), ("ThreeSix", F36)):
        b = B[m]["read=0.1x"]
        mac[f"BEciLo{key}"] = f"{b['ci95'][0]:.2f}"
        mac[f"BEnever{key}"] = f"{b['frac_never_breaks_even'] * 100:.0f}"
        mac[f"BEbelowObs{key}"] = f"{b['frac_below_observed_0.24'] * 100:.0f}"
        mac[f"BEn{key}"] = str(b["n_tasks"])
open(OUT / "followup_macros.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(mac.items())))
print(len(mac), "macros;", sorted(p.name for p in OUT.glob("*fu*")))
