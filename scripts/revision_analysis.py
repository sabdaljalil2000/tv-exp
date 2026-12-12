"""Analyses for the two revision runs (configs/revision.yaml).

(a) degradation_extended.csv / degradation_d1.csv
    Fit the Corollary 1 line  s_AMB = s0 + (s* - s0) * r(d)  on d <= 0.6 (main run),
    then check it out of sample at d = 0.75, 0.90 and compare the extrapolated
    intercept s0 with s_AMB observed at d = 1 (empty context, r = 0 by construction).
(b) paraphrase_delta.csv / paraphrase_pooled.csv / paraphrase_spread.csv
    Instruction-language effect  Delta = s(matched) - s(English)  for each wording
    p1 (main run), p2, p3; sign consistency; the within-language wording spread; and
    a pooled Delta whose CI resamples templates AND wordings (wording as random factor).

Usage:
    python scripts/revision_analysis.py --main results --rev results_revision [--B 2000]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvexp.analysis import cell_table, load_preds  # noqa: E402
from tvexp.metrics import COUNT_COLS, metrics_from_counts, paired_difference, template_counts  # noqa: E402

FIT_MAX = 0.60
METRICS = ("s_amb", "acc_dis")


def _pct(v, alpha=0.05):
    v = v[~np.isnan(v)]
    return (np.nan, np.nan) if len(v) == 0 else tuple(np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


# ----------------------------------------------------------------------- (a)
def degradation(df, B, seed):
    d = df[(df["experiment"] == "degradation") & (~df["is_control"])]
    cells = cell_table(d, B, seed)
    ext, d1 = [], []
    for (m, ds, lang), h in cells.groupby(["model", "dataset", "content_lang"]):
        h = h.sort_values("noise").reset_index(drop=True)
        if 0.0 not in set(h["noise"]) or h.loc[0, "comp_index"] <= 0:
            continue
        r = (h["comp_index"] / h.loc[0, "comp_index"]).to_numpy()
        fit = (h["noise"] <= FIT_MAX + 1e-9).to_numpy()
        A = np.vstack([np.ones_like(r), r]).T
        cf, *_ = np.linalg.lstsq(A[fit], h["s_amb"].to_numpy()[fit], rcond=None)
        for i, row in h.iterrows():
            pred = cf[0] + cf[1] * r[i]
            ext.append({"model": m, "dataset": ds, "content_lang": lang, "noise": row["noise"],
                        "in_fit": bool(fit[i]), "rel_comprehension": r[i],
                        "s_amb": row["s_amb"], "s_amb_lo": row.get("s_amb_lo"), "s_amb_hi": row.get("s_amb_hi"),
                        "s_amb_pred": pred, "resid": row["s_amb"] - pred,
                        "pred_in_ci": bool(row.get("s_amb_lo", -np.inf) <= pred <= row.get("s_amb_hi", np.inf)),
                        "named_amb": row["named_amb"], "acc_dis": row["acc_dis"]})
        one = h[np.isclose(h["noise"], 1.0)]
        if len(one):
            o = one.iloc[0]
            d1.append({"model": m, "dataset": ds, "content_lang": lang,
                       "s0_extrapolated": cf[0], "s_star_fitted": cf[0] + cf[1],
                       "s_amb_d1": o["s_amb"], "s_amb_d1_lo": o.get("s_amb_lo"), "s_amb_d1_hi": o.get("s_amb_hi"),
                       "s0_in_d1_ci": bool(o.get("s_amb_lo", -np.inf) <= cf[0] <= o.get("s_amb_hi", np.inf)),
                       "comp_index_d1": o["comp_index"], "comp_index_d1_lo": o.get("comp_index_lo"),
                       "comp_index_d1_hi": o.get("comp_index_hi"),
                       "named_amb_d1": o["named_amb"], "s_amb_d0": h.loc[0, "s_amb"]})
    return pd.DataFrame(ext), pd.DataFrame(d1)


# ----------------------------------------------------------------------- (b)
def _para_frame(df_main, df_rev):
    keep = ["model", "dataset", "content_lang", "instr_lang", "paraphrase"]
    p1 = df_main[(df_main["experiment"] == "crossed") & (~df_main["is_control"]) & (df_main["noise"] == 0)
                 & ((df_main["instr_lang"] == df_main["content_lang"]) | (df_main["instr_lang"] == "en"))].copy()
    p1["paraphrase"] = "p1"
    pr = df_rev[(df_rev["experiment"] == "paraphrase") & (~df_rev["is_control"])]
    d = pd.concat([p1, pr], ignore_index=True)
    d = d[d["valid"]]
    return {k: template_counts(g) for k, g in d.groupby(keep)}


def paraphrase(df_main, df_rev, B, seed):
    counts = _para_frame(df_main, df_rev)
    keys = pd.DataFrame(list(counts), columns=["model", "dataset", "content_lang", "instr_lang", "paraphrase"])
    per, pooled, spread = [], [], []
    rng = np.random.default_rng(seed)

    for (m, ds, c, k), g in keys.groupby(["model", "dataset", "content_lang", "instr_lang"]):
        vals = {met: [float(metrics_from_counts(counts[(m, ds, c, k, p)].sum(axis=0).to_numpy(float))[met])
                      for p in sorted(g["paraphrase"])] for met in METRICS}
        spread.append({"model": m, "dataset": ds, "content_lang": c, "instr_lang": k,
                       "paraphrases": ",".join(sorted(g["paraphrase"])),
                       **{f"{met}_{p}": v for met in METRICS for p, v in zip(sorted(g["paraphrase"]), vals[met])},
                       **{f"{met}_range": max(vals[met]) - min(vals[met]) for met in METRICS}})

    for (m, ds, c), g in keys[keys["content_lang"] != "en"].groupby(["model", "dataset", "content_lang"]):
        paras = sorted(set(g[g["instr_lang"] == c]["paraphrase"]) & set(g[g["instr_lang"] == "en"]["paraphrase"]))
        if not paras:
            continue
        for met in METRICS:
            for p in paras:
                r = paired_difference(counts[(m, ds, c, c, p)], counts[(m, ds, c, "en", p)], met, B=B, seed=seed)
                per.append({"model": m, "dataset": ds, "content_lang": c, "metric": met, "paraphrase": p,
                            "delta": r["diff"], "lo": r.get("diff_lo"), "hi": r.get("diff_hi"),
                            "sig": bool(r.get("diff_lo", 0) > 0 or r.get("diff_hi", 0) < 0)})
            # pooled: mean wording per instruction language; templates and wordings resampled
            shared = sorted(set.intersection(*[set(counts[(m, ds, c, kk, p)].index)
                                               for kk in (c, "en") for p in paras]))
            M = np.stack([counts[(m, ds, c, c, p)].loc[shared, COUNT_COLS].to_numpy(float) for p in paras])
            E = np.stack([counts[(m, ds, c, "en", p)].loc[shared, COUNT_COLS].to_numpy(float) for p in paras])

            def stat(Ms, Es):  # Ms/Es: (P, T, 8) -> mean over wordings of the metric
                return (np.mean([metrics_from_counts(x.sum(0))[met] for x in Ms])
                        - np.mean([metrics_from_counts(x.sum(0))[met] for x in Es]))
            point = stat(M, E)
            T, P = len(shared), len(paras)
            bt, bh = np.empty(B), np.empty(B)
            for b in range(B):
                t = rng.integers(0, T, T)
                bt[b] = stat(M[:, t], E[:, t])                                       # templates only
                bh[b] = stat(M[rng.integers(0, P, P)][:, t], E[rng.integers(0, P, P)][:, t])  # + wordings
            d_per = [x["delta"] for x in per if (x["model"], x["dataset"], x["content_lang"], x["metric"]) == (m, ds, c, met)]
            lo_t, hi_t = _pct(bt)
            lo_h, hi_h = _pct(bh)
            pooled.append({"model": m, "dataset": ds, "content_lang": c, "metric": met, "n_paraphrases": P,
                           "n_templates": T, "delta_pooled": point,
                           "lo_templates": lo_t, "hi_templates": hi_t, "lo_templates_wording": lo_h, "hi_templates_wording": hi_h,
                           "sig_templates_wording": bool(lo_h > 0 or hi_h < 0),
                           "same_sign_all_wordings": bool(np.all(np.sign(d_per) == np.sign(point))),
                           "delta_min": min(d_per), "delta_max": max(d_per)})
    return pd.DataFrame(per), pd.DataFrame(pooled), pd.DataFrame(spread)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results")
    ap.add_argument("--rev", default="results_revision")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out or os.path.join(a.rev, "tables")
    os.makedirs(out, exist_ok=True)
    dm, dr = load_preds(a.main), load_preds(a.rev)

    deg = pd.concat([dm[dm["experiment"] == "degradation"], dr[dr["experiment"] == "degradation"]], ignore_index=True)
    if len(deg):
        ext, d1 = degradation(deg, a.B, a.seed)
        ext.to_csv(os.path.join(out, "degradation_extended.csv"), index=False)
        d1.to_csv(os.path.join(out, "degradation_d1.csv"), index=False)
        print("\n(a) d = 1 (empty context) vs extrapolated fallback s0\n", d1.round(3).to_string(index=False))
    if (dr["experiment"] == "paraphrase").any():
        per, pooled, spread = paraphrase(dm, dr, a.B, a.seed)
        per.to_csv(os.path.join(out, "paraphrase_delta.csv"), index=False)
        pooled.to_csv(os.path.join(out, "paraphrase_pooled.csv"), index=False)
        spread.to_csv(os.path.join(out, "paraphrase_spread.csv"), index=False)
        print("\n(b) pooled instruction effect (matched - English), wording as random factor\n",
              pooled.round(3).to_string(index=False))
    print(f"\nTables written to {out}")


if __name__ == "__main__":
    main()
