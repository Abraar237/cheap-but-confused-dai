"""Bootstrap 95% CI for the history cache hit rate at which append-only (L1) breaks even with redaction (L3)
per correct episode. Tasks are resampled with replacement and each resampled task keeps both of its layouts,
so the L1 and L3 arms stay paired. Episode costs come from analyze_followup.episode_cost, the same price model
as the point estimate. Writes results/breakeven_ci.json. Seeded; re-running is identical.

    python3 experiments/breakeven_ci.py
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_followup import ROOT, main_rows, episode_cost

rng = np.random.default_rng(20261218)
NB = 5000
HS = np.linspace(0, 1, 401)
out = {}
for model in ("google/gemini-3.1-flash-lite", "google/gemini-3.6-flash", "google/gemini-2.5-flash"):
    R = main_rows(model)
    l1 = {r["task_id"]: r for r in R if r["layout"] == "L1"}
    l3 = {r["task_id"]: r for r in R if r["layout"] == "L3"}
    ids = sorted(set(l1) & set(l3))
    res = {}
    for mult in (0.1, 0.0):
        c1 = np.array([[episode_cost(l1[i], model, h=h, read_mult=mult) for h in HS] for i in ids])  # tasks x h
        c3 = np.array([episode_cost(l3[i], model, read_mult=mult) for i in ids])
        s1 = np.array([bool(l1[i]["episode_success"]) for i in ids], float)
        s3 = np.array([bool(l3[i]["episode_success"]) for i in ids], float)

        def be(idx):
            f = c1[idx].mean(0) / s1[idx].mean(); t = c3[idx].mean() / s3[idx].mean()
            ok = np.where(f <= t)[0]
            return float(HS[ok[0]]) if ok.size else np.inf  # inf: L1 never breaks even, even at h = 1

        point = be(np.arange(len(ids)))
        boots = np.array([be(rng.integers(0, len(ids), len(ids))) for _ in range(NB)])
        fin = boots[np.isfinite(boots)]
        res[f"read={mult}x"] = {"n_tasks": len(ids), "point": None if not np.isfinite(point) else round(point, 3),
                                "ci95": [round(float(np.percentile(boots, 2.5)), 3) if np.isfinite(np.percentile(boots, 2.5)) else None,
                                         round(float(np.percentile(boots, 97.5)), 3) if np.isfinite(np.percentile(boots, 97.5)) else None],
                                "frac_never_breaks_even": round(float(np.mean(~np.isfinite(boots))), 4),
                                "frac_below_observed_0.24": round(float(np.mean(boots <= 0.24)), 4)}
    out[model] = res
json.dump(out, open(ROOT / "results" / "breakeven_ci.json", "w"), indent=1)
print(json.dumps(out, indent=1))
