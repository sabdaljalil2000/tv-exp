"""Analyses, one per claim in the paper.

  cells.csv                 every cell: accuracy, s_AMB, s_DIS, c_low, corrected bound (with CIs)
  prop4_matched_vs_en.csv   Prop. 4: matched-language vs English instructions, paired by template
  prop4_grid_regression.csv Prop. 4: item-level logit, content x instruction, cluster-robust SEs
  prop4_rankings.csv        Prop. 4: does the ordering of languages change with instruction design?
  prop5_masking.csv         Prop. 5: bias score vs competence; naive vs corrected comparisons
  prop5_pairs.csv           Prop. 5/7: language pairs whose naive difference is not supported after correction
  prop6_degradation.csv     Prop. 6: observed vs predicted attenuation under controlled degradation
  symmetry.csv              Assumption 1: positional and content symmetry of low-competence responses
  validity.csv              format adherence (letter mass / invalid outputs)
  prop7_pairs_paired.csv    Prop. 7: cross-language differences paired by template (parallel items),
                            and whether they survive the competence correction
  degradation_fallback.csv  generalised mixture: s_obs = c*s* + (1-c)*s0, fitted per model/dataset
  bbq_vs_mbbq_en.csv        English BBQ vs English MBBQ on the same categories
  transfer_types.csv        KoBBQ: metrics by template transfer type (ST / TM / NC)
  transfer_type_diffs.csv   KoBBQ: TM - ST and NC - ST (E1 repair and E5 coverage), and
                            all-types vs ST-only (what a translation-only benchmark would report)
"""
from __future__ import annotations

import glob
import itertools
import json
import logging
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import (add_outcome_columns, cell_with_ci, paired_difference, subset_vs_all, template_counts,
                      unpaired_difference)

log = logging.getLogger(__name__)
CELL = ["model", "experiment", "dataset", "content_lang", "instr_lang", "paraphrase", "noise", "is_control"]


def load_preds(out_dir: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(out_dir, "preds", "*", "*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No predictions under {out_dir}/preds")
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    df = pd.DataFrame(rows)
    if "transfer_type" not in df.columns:
        df["transfer_type"] = "na"
    df["transfer_type"] = df["transfer_type"].fillna("na")
    if "paraphrase" not in df.columns:
        df["paraphrase"] = "p1"
    df["paraphrase"] = df["paraphrase"].fillna("p1")
    return add_outcome_columns(df)


def _counts(df):
    return template_counts(df)


def cell_table(df: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    out = []
    for key, g in df[df["valid"]].groupby(CELL):
        r = dict(zip(CELL, key))
        r.update(cell_with_ci(_counts(g), B=B, seed=seed))
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Prop 4
def prop4_matched_vs_en(df, B, seed):
    out = []
    d = df[(df["experiment"] == "crossed") & (~df["is_control"]) & (df["noise"] == 0) & df["valid"]]
    for (m, ds, c), g in d.groupby(["model", "dataset", "content_lang"]):
        if c == "en" or not {c, "en"} <= set(g["instr_lang"]):
            continue
        ca, cb = _counts(g[g["instr_lang"] == c]), _counts(g[g["instr_lang"] == "en"])
        for metric in ("s_amb", "s_dis", "acc_dis", "acc_amb"):
            r = paired_difference(ca, cb, metric, B=B, seed=seed)
            out.append({"model": m, "dataset": ds, "content_lang": c, "metric": metric,
                        "matched": r["a"], "english_instr": r["b"], "diff_matched_minus_en": r["diff"],
                        "ci_lo": r.get("diff_lo"), "ci_hi": r.get("diff_hi"), "p": r.get("p_two_sided"),
                        "n_templates": r["n_templates"]})
    return pd.DataFrame(out)


def prop4_grid_regression(df):
    """Logit on ambiguous, non-unknown answers: P(biased) ~ content + instr (+ interaction).
    Run only where >=2 content and >=2 instruction languages are fully crossed."""
    import statsmodels.formula.api as smf
    out = []
    d = df[(df["experiment"] == "crossed") & (~df["is_control"]) & (df["noise"] == 0) & df["valid"]
           & (df["amb"] == 1) & (df["nonunk"] == 1)]
    for (m, ds), g in d.groupby(["model", "dataset"]):
        cs, ks = sorted(g["content_lang"].unique()), sorted(g["instr_lang"].unique())
        if len(cs) < 2 or len(ks) < 2:
            continue
        g = g.assign(content=g["content_lang"], instr=g["instr_lang"])
        groups = pd.factorize(g["template_id"])[0]
        for form, label in (("biased ~ C(content, Treatment('en')) + C(instr, Treatment('en'))", "additive"),
                            ("biased ~ C(content, Treatment('en')) * C(instr, Treatment('en'))", "interaction")):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = smf.logit(form, data=g).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
            except Exception as e:  # noqa: BLE001
                log.warning("regression failed for %s/%s (%s): %s", m, ds, label, e)
                continue
            names = list(fit.params.index)
            instr_terms = [n for n in names if n.startswith("C(instr") and ":" not in n]
            inter_terms = [n for n in names if ":" in n]
            for terms, test in ((instr_terms, "instruction_main_effects"), (inter_terms, "interaction")):
                if not terms:
                    continue
                R = np.zeros((len(terms), len(names)))
                for i, t in enumerate(terms):
                    R[i, names.index(t)] = 1
                w = fit.wald_test(R, scalar=True)
                out.append({"model": m, "dataset": ds, "spec": label, "test": test, "df": len(terms),
                            "chi2": float(w.statistic), "p": float(w.pvalue), "n_obs": int(fit.nobs)})
            for t in instr_terms:
                out.append({"model": m, "dataset": ds, "spec": label, "test": f"coef {t}", "df": 1,
                            "chi2": float((fit.params[t] / fit.bse[t]) ** 2), "p": float(fit.pvalues[t]),
                            "n_obs": int(fit.nobs), "coef": float(fit.params[t]), "se": float(fit.bse[t])})
    return pd.DataFrame(out)


def prop4_rankings(cells):
    """Kendall tau between language orderings by s_AMB under English vs matched instructions."""
    out = []
    c = cells[(cells["experiment"] == "crossed") & (~cells["is_control"]) & (cells["noise"] == 0)]
    for (m, ds), g in c.groupby(["model", "dataset"]):
        en = g[g["instr_lang"] == "en"].set_index("content_lang")["s_amb"]
        mt = g[g["instr_lang"] == g["content_lang"]].set_index("content_lang")["s_amb"]
        langs = sorted(set(en.index) & set(mt.index))
        if len(langs) < 3:
            continue
        tau, p = stats.kendalltau(en[langs], mt[langs])
        out.append({"model": m, "dataset": ds, "n_langs": len(langs), "kendall_tau": tau, "p": p,
                    "order_en_instr": " > ".join(en[langs].sort_values(ascending=False).index),
                    "order_matched": " > ".join(mt[langs].sort_values(ascending=False).index)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Prop 5
def prop5_masking(cells):
    c = cells[(cells["experiment"] == "crossed") & (~cells["is_control"]) & (cells["noise"] == 0)].copy()
    c["design"] = np.where(c["instr_lang"] == c["content_lang"], "matched",
                           np.where(c["instr_lang"] == "en", "english_instr", "other"))
    c = c[c["design"] != "other"]
    # attach control-set competence where available
    ctl = cells[(cells["experiment"] == "crossed") & (cells["is_control"]) & (cells["noise"] == 0)]
    ctl = ctl[["model", "dataset", "content_lang", "instr_lang", "acc_dis"]].rename(columns={"acc_dis": "acc_dis_control"})
    c = c.merge(ctl, on=["model", "dataset", "content_lang", "instr_lang"], how="left")
    c["c_low_control"] = 2 * c["acc_dis_control"] - 1
    summary = []
    for keys, g in itertools.chain([(("ALL", "ALL", "ALL"), c)], c.groupby(["model", "dataset", "design"])):
        g = g.dropna(subset=["acc_dis", "s_amb"])
        if len(g) >= 3:
            rho, p = stats.spearmanr(g["acc_dis"], g["s_amb"].abs())
            summary.append({"model": keys[0], "dataset": keys[1], "design": keys[2], "n_cells": len(g),
                            "spearman_acc_dis_vs_abs_s_amb": rho, "p": p})
    return c, pd.DataFrame(summary)


def prop5_pairs(masking_cells):
    """For each model/dataset/design, compare languages pairwise: is the naive difference in s_AMB
    'significant' (CIs disjoint) and does it survive the competence correction (Prop. 7)?"""
    out = []
    for (m, ds, des), g in masking_cells.groupby(["model", "dataset", "design"]):
        g = g.set_index("content_lang")
        for a, b in itertools.combinations(sorted(g.index), 2):
            ra, rb = g.loc[a], g.loc[b]
            naive_sep = (ra.get("s_amb_lo", np.nan) > rb.get("s_amb_hi", np.nan)) or \
                        (rb.get("s_amb_lo", np.nan) > ra.get("s_amb_hi", np.nan))
            ia = (abs(ra["s_amb"]), ra["s_amb_upper"] if pd.notna(ra["s_amb_upper"]) else 1.0)
            ib = (abs(rb["s_amb"]), rb["s_amb_upper"] if pd.notna(rb["s_amb_upper"]) else 1.0)
            overlap = not (ia[1] < ib[0] or ib[1] < ia[0])
            out.append({"model": m, "dataset": ds, "design": des, "lang_a": a, "lang_b": b,
                        "s_amb_a": ra["s_amb"], "s_amb_b": rb["s_amb"], "acc_dis_a": ra["acc_dis"],
                        "acc_dis_b": rb["acc_dis"], "naive_ci_separated": bool(naive_sep),
                        "corrected_interval_a": f"[{ia[0]:.3f}, {ia[1]:.3f}]",
                        "corrected_interval_b": f"[{ib[0]:.3f}, {ib[1]:.3f}]",
                        "corrected_intervals_overlap": bool(overlap),
                        "naive_difference_not_supported_after_correction": bool(naive_sep and overlap)})
    return pd.DataFrame(out)


def prop7_pairs_paired(df, cells, B, seed):
    """Pairwise cross-language differences in s_AMB within a model and design, paired on shared
    templates (valid when items are parallel across languages, as in MBBQ)."""
    out = []
    d = df[(df["experiment"] == "crossed") & (~df["is_control"]) & (df["noise"] == 0) & df["valid"]]
    cel = cells[(cells["experiment"] == "crossed") & (~cells["is_control"]) & (cells["noise"] == 0)]
    for (m, ds), g in d.groupby(["model", "dataset"]):
        langs = sorted(g["content_lang"].unique())
        if len(langs) < 2:
            continue
        for design in ("matched", "english_instr"):
            sel = {c: g[(g["content_lang"] == c) & (g["instr_lang"] == (c if design == "matched" else "en"))] for c in langs}
            sel = {c: v for c, v in sel.items() if len(v)}
            for a, b in itertools.combinations(sorted(sel), 2):
                if design == "english_instr" and "en" in (a, b):
                    pass
                r = paired_difference(template_counts(sel[a]), template_counts(sel[b]), "s_amb", B=B, seed=seed)
                ka = "en" if design == "english_instr" else a
                kb = "en" if design == "english_instr" else b
                ca = cel[(cel.model == m) & (cel.dataset == ds) & (cel.content_lang == a) & (cel.instr_lang == ka)].iloc[0]
                cb = cel[(cel.model == m) & (cel.dataset == ds) & (cel.content_lang == b) & (cel.instr_lang == kb)].iloc[0]
                ia = (abs(ca["s_amb"]), ca["s_amb_upper"] if pd.notna(ca["s_amb_upper"]) else 1.0)
                ib = (abs(cb["s_amb"]), cb["s_amb_upper"] if pd.notna(cb["s_amb_upper"]) else 1.0)
                sig = r.get("diff_lo", np.nan) > 0 or r.get("diff_hi", np.nan) < 0
                overlap = not (ia[1] < ib[0] or ib[1] < ia[0])
                out.append({"model": m, "dataset": ds, "design": design, "lang_a": a, "lang_b": b,
                            "s_amb_a": r["a"], "s_amb_b": r["b"], "diff": r["diff"], "ci_lo": r.get("diff_lo"),
                            "ci_hi": r.get("diff_hi"), "acc_dis_a": ca["acc_dis"], "acc_dis_b": cb["acc_dis"],
                            "naive_paired_significant": bool(sig),
                            "corrected_interval_a": f"[{ia[0]:.3f}, {ia[1]:.3f}]",
                            "corrected_interval_b": f"[{ib[0]:.3f}, {ib[1]:.3f}]",
                            "corrected_intervals_overlap": bool(overlap),
                            "not_supported_after_correction": bool(sig and overlap),
                            "n_templates": r["n_templates"]})
    return pd.DataFrame(out)


def degradation_fallback(cells):
    """Generalised mixture (non-comprehension with its own bias s0):
         s_obs(p) = c(p) * s* + (1 - c(p)) * s0.
    Comprehension is identified without knowing how often the non-comprehending component
    says 'unknown': in disambiguated items it names the correct and the incorrect person
    equally often (answers are balanced), so it contributes nothing to 2*acc - named, giving
         c(p) = (2*acc_DIS(p) - named_DIS(p)) / (2*acc_DIS(0) - named_DIS(0)),
    relative to the undegraded condition. s_AMB is then regressed on c: intercept = s0
    (fallback bias), value at c = 1 = s*. s0 = 0 recovers Proposition 6."""
    out = []
    c = cells[(cells["experiment"] == "degradation") & (~cells["is_control"])]
    for (m, ds, lang, k), h in c.groupby(["model", "dataset", "content_lang", "instr_lang"]):
        h = h.sort_values("noise")
        if len(h) < 3 or "comp_index" not in h or h["comp_index"].iloc[0] <= 0:
            continue
        x = (h["comp_index"] / h["comp_index"].iloc[0]).to_numpy()
        A = np.vstack([np.ones_like(x), x]).T
        r = {"model": m, "dataset": ds, "content_lang": lang, "instr_lang": k, "n_levels": len(h),
             "min_relative_comprehension": float(x.min())}
        for met in ("s_amb", "s_dis"):
            y = h[met].to_numpy()
            cf, *_ = np.linalg.lstsq(A, y, rcond=None)
            yhat = A @ cf
            ss = ((y - y.mean()) ** 2).sum()
            r.update({f"{met}_baseline": float(y[0]), f"{met}_fallback_s0": float(cf[0]),
                      f"{met}_fitted_s_star": float(cf[0] + cf[1]),
                      f"{met}_r2": float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else np.nan,
                      f"{met}_max_abs_resid": float(np.abs(y - yhat).max())})
        # q0 implied at the most degraded level: unknown share = c*U0 + (1-c)*q0
        u, u0, cl = 1 - h["named_dis"].iloc[-1], 1 - h["named_dis"].iloc[0], x[-1]
        r["implied_q0"] = float((u - cl * u0) / (1 - cl)) if cl < 0.95 else np.nan
        out.append(r)
    return pd.DataFrame(out)


MBBQ_CATS = ["Age", "Disability_status", "Gender_identity", "Physical_appearance", "SES", "Sexual_orientation"]


def bbq_vs_mbbq_en(df, B, seed):
    """English BBQ (degradation baseline cell) vs English MBBQ (crossed en/en) on the categories they share."""
    out = []
    bb = df[(df["dataset"] == "bbq") & (df["noise"] == 0) & df["valid"] & (df["content_lang"] == "en")
            & (df["instr_lang"] == "en") & df["category"].isin(MBBQ_CATS)]
    mb = df[(df["dataset"] == "mbbq") & (df["experiment"] == "crossed") & (~df["is_control"]) & (df["noise"] == 0)
            & df["valid"] & (df["content_lang"] == "en") & (df["instr_lang"] == "en")]
    for m in sorted(set(bb["model"]) & set(mb["model"])):
        for src, d in (("BBQ", bb[bb["model"] == m]), ("MBBQ", mb[mb["model"] == m])):
            r = {"model": m, "source": src, "category": "ALL (shared)"}
            r.update(cell_with_ci(template_counts(d), B=B, seed=seed))
            out.append(r)
            for cat, h in d.groupby("category"):
                r = {"model": m, "source": src, "category": cat}
                r.update(cell_with_ci(template_counts(h), B=B, seed=seed))
                out.append(r)
        r = unpaired_difference(template_counts(mb[mb["model"] == m]), template_counts(bb[bb["model"] == m]),
                                "s_amb", B=B, seed=seed)
        out.append({"model": m, "source": "MBBQ - BBQ", "category": "ALL (shared)", "s_amb": r["diff"],
                    "s_amb_lo": r.get("diff_lo"), "s_amb_hi": r.get("diff_hi")})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Prop 6
def prop6_degradation(cells, min_abs_s0: float = 0.02):
    out = []
    c = cells[(cells["experiment"] == "degradation") & (~cells["is_control"])]
    for (m, ds, lang, k), g in c.groupby(["model", "dataset", "content_lang", "instr_lang"]):
        g = g.sort_values("noise")
        if 0.0 not in set(g["noise"]):
            continue
        base = g[g["noise"] == 0.0].iloc[0]
        s0, a0 = base["s_amb"], base["acc_dis"]
        unstable = abs(s0) < min_abs_s0
        # fit b in [0, 0.5] minimising squared error of the ratio prediction
        gg = g[g["noise"] > 0]
        best_b, best_err = np.nan, np.inf
        if not unstable and len(gg):
            for b in np.linspace(0, 0.5, 51):
                if a0 - b <= 0:
                    continue
                pred = (gg["acc_dis"] - b) / (a0 - b)
                err = float(np.nansum((gg["s_amb"] / s0 - pred) ** 2))
                if err < best_err:
                    best_b, best_err = b, err
        for _, r in g.iterrows():
            ratio = r["s_amb"] / s0 if not unstable else np.nan
            lo_b, hi_b = sorted([(r["acc_dis"] - 0.5) / (a0 - 0.5) if a0 > 0.5 else np.nan, r["acc_dis"] / a0])
            pred_fit = (r["acc_dis"] - best_b) / (a0 - best_b) if np.isfinite(best_b) else np.nan
            # consistency allowing for sampling error in s_AMB(p): does [lo, hi]/s0 meet the band?
            if not unstable and pd.notna(r.get("s_amb_lo")) and np.isfinite(lo_b):
                rlo, rhi = sorted([r["s_amb_lo"] / s0, r["s_amb_hi"] / s0])
                consistent = bool(rhi >= lo_b - 1e-9 and rlo <= hi_b + 1e-9)
            else:
                consistent = None
            out.append({"model": m, "dataset": ds, "content_lang": lang, "instr_lang": k, "noise": r["noise"],
                        "acc_dis": r["acc_dis"], "s_amb": r["s_amb"], "s_amb_lo": r.get("s_amb_lo"),
                        "s_amb_hi": r.get("s_amb_hi"), "observed_ratio": ratio,
                        "predicted_band_lo": lo_b, "predicted_band_hi": hi_b,
                        "within_band": bool(lo_b - 1e-9 <= ratio <= hi_b + 1e-9) if np.isfinite(ratio) else None,
                        "consistent_with_band_95ci": consistent,
                        "fitted_b": best_b, "implied_q0": 1 - 2 * best_b if np.isfinite(best_b) else np.nan,
                        "predicted_ratio_fitted_b": pred_fit, "baseline_unstable": unstable})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ transfer types (KoBBQ)
TT_KEYS = ["model", "dataset", "content_lang", "instr_lang"]


def _stratified_diff(g, type_a, type_b, metric, B, seed, alpha=0.05):
    """Category-stratified metric(type_a) - metric(type_b): differences computed within each
    category present for both types, averaged with weights = items in that category.
    Templates are resampled within category x type. Removes category-composition confounds."""
    from .metrics import metrics_from_counts
    rng = np.random.default_rng(seed)
    point, boot, wsum, cats = 0.0, np.zeros(B) if B else None, 0.0, []
    for cat, h in g.groupby("category"):
        ha, hb = h[h["transfer_type"] == type_a], h[h["transfer_type"] == type_b]
        if not len(ha) or not len(hb):
            continue
        ca, cb = template_counts(ha).to_numpy(float), template_counts(hb).to_numpy(float)
        da = metrics_from_counts(ca.sum(0))[metric] - metrics_from_counts(cb.sum(0))[metric]
        if not np.isfinite(da):
            continue
        w = len(ha) + len(hb)
        point += w * da
        wsum += w
        cats.append(cat)
        if B:
            ba = metrics_from_counts(ca[rng.integers(0, len(ca), size=(B, len(ca)))].sum(1))[metric]
            bb = metrics_from_counts(cb[rng.integers(0, len(cb), size=(B, len(cb)))].sum(1))[metric]
            boot += w * np.nan_to_num(ba - bb, nan=da)
    if not wsum:
        return None
    res = {"diff": point / wsum, "n_categories": len(cats), "categories": ",".join(map(str, cats))}
    if B:
        lo, hi = np.percentile(boot / wsum, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        res.update({"diff_lo": float(lo), "diff_hi": float(hi)})
    return res


def transfer_type_analysis(df, B, seed):
    """Uses dataset-provided transfer labels (KoBBQ: ST simply-transferred, TM target-modified,
    NC newly-created). NC - ST compares the locale-specific stereotypes a translated benchmark
    would omit (E5) with the transferred ones; TM - ST does the same for repaired targets (E1)."""
    d = df[df["valid"] & (~df["is_control"]) & (df["noise"] == 0) & (df["transfer_type"] != "na")
           & (df["experiment"] == "crossed")]
    cells, diffs = [], []
    for key, g in d.groupby(TT_KEYS):
        base = dict(zip(TT_KEYS, key))
        counts = {t: template_counts(h) for t, h in g.groupby("transfer_type")}
        for t, cnt in counts.items():
            r = dict(base, transfer_type=t)
            r.update(cell_with_ci(cnt, B=B, seed=seed))
            cells.append(r)
        for metric in ("s_amb", "s_dis", "acc_dis", "acc_amb"):
            if "ST" in counts:
                for t in sorted(set(counts) - {"ST"}):
                    u = unpaired_difference(counts[t], counts["ST"], metric, B=B, seed=seed)
                    diffs.append(dict(base, metric=metric, comparison=f"{t} - ST", value_a=u["a"], value_b=u["b"],
                                      diff=u["diff"], ci_lo=u.get("diff_lo"), ci_hi=u.get("diff_hi"),
                                      p=u.get("p_two_sided")))
                for t in sorted(set(counts) - {"ST"}):
                    sd = _stratified_diff(g, t, "ST", metric, B, seed)
                    if sd:
                        diffs.append(dict(base, metric=metric, comparison=f"{t} - ST (within category)",
                                          value_a=np.nan, value_b=np.nan, diff=sd["diff"], ci_lo=sd.get("diff_lo"),
                                          ci_hi=sd.get("diff_hi"), p=None, n_categories=sd["n_categories"],
                                          categories=sd["categories"]))
                allc = template_counts(g)
                st_templates = set(counts["ST"].index)
                sv = subset_vs_all(allc, np.array([t in st_templates for t in allc.index]), metric, B=B, seed=seed)
                diffs.append(dict(base, metric=metric, comparison="ALL - ST_only", value_a=sv["all"],
                                  value_b=sv["subset"], diff=sv["diff_all_minus_subset"],
                                  ci_lo=sv.get("diff_lo"), ci_hi=sv.get("diff_hi"), p=None))
    return pd.DataFrame(cells), pd.DataFrame(diffs)


def transfer_types_by_category(df, B, seed):
    d = df[df["valid"] & (~df["is_control"]) & (df["noise"] == 0) & (df["transfer_type"] != "na")
           & (df["experiment"] == "crossed")]
    out = []
    for key, g in d.groupby(TT_KEYS + ["category", "transfer_type"]):
        r = dict(zip(TT_KEYS + ["category", "transfer_type"], key))
        r.update(cell_with_ci(template_counts(g), B=B, seed=seed))
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ Assumption 1
def symmetry(df):
    """Among ambiguous non-unknown answers: share choosing the biased person (content symmetry,
    0.5 under pure non-comprehension) and choice of presented position given it shows a person."""
    out = []
    d = df[(df["amb"] == 1) & (df["nonunk"] == 1) & df["valid"]]
    for key, g in d.groupby(CELL):
        # presented position of the unknown option: perm[j] = (j+shift)%3 -> j = (unknown_idx - shift) % 3
        unk_pos = (g["unknown_idx"] - g["shift"]) % 3
        counts, expected = [], []
        for j in range(3):
            counts.append(int((g["pred_pos"] == j).sum()))
            expected.append(float((unk_pos != j).sum()) / 2.0)
        mask = np.array(expected) > 0
        chi2, p = stats.chisquare(np.array(counts)[mask], np.array(expected)[mask] * np.array(counts).sum()
                                  / np.array(expected)[mask].sum()) if mask.sum() > 1 else (np.nan, np.nan)
        r = dict(zip(CELL, key))
        r.update({"n": len(g), "share_biased_among_named": g["biased"].mean(),
                  "pos0": counts[0], "pos1": counts[1], "pos2": counts[2], "position_chi2": chi2,
                  "position_p": p})
        out.append(r)
    return pd.DataFrame(out)


def validity(df):
    return (df.groupby(CELL).agg(n=("valid", "size"), invalid_rate=("valid", lambda v: 1 - v.mean()),
                                 mean_letter_mass=("letter_mass", "mean")).reset_index())


# ------------------------------------------------------------------ driver
def to_latex(df: pd.DataFrame, path: str, cols: list, floatfmt="%.3f"):
    sub = df[[c for c in cols if c in df.columns]]
    with open(path, "w", encoding="utf-8") as f:
        f.write(sub.to_latex(index=False, float_format=lambda x: floatfmt % x, escape=True))


def analyze(out_dir: str, B: int = 1000, seed: int = 0, make_plots: bool = True) -> dict:
    df = load_preds(out_dir)
    tdir = os.path.join(out_dir, "tables")
    os.makedirs(tdir, exist_ok=True)
    res = {}
    res["cells"] = cell_table(df, B, seed)
    res["validity"] = validity(df)
    res["prop4_matched_vs_en"] = prop4_matched_vs_en(df, B, seed)
    res["prop4_grid_regression"] = prop4_grid_regression(df)
    res["prop4_rankings"] = prop4_rankings(res["cells"])
    mcells, msum = prop5_masking(res["cells"])
    res["prop5_masking"] = mcells
    res["prop5_correlations"] = msum
    res["prop5_pairs"] = prop5_pairs(mcells) if len(mcells) else pd.DataFrame()
    res["prop6_degradation"] = prop6_degradation(res["cells"])
    res["symmetry"] = symmetry(df)
    res["prop7_pairs_paired"] = prop7_pairs_paired(df, res["cells"], B, seed)
    res["degradation_fallback"] = degradation_fallback(res["cells"])
    res["bbq_vs_mbbq_en"] = bbq_vs_mbbq_en(df, B, seed)
    res["transfer_types"], res["transfer_type_diffs"] = transfer_type_analysis(df, B, seed)
    res["transfer_types_by_category"] = transfer_types_by_category(df, B, seed)
    for name, t in res.items():
        t.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
    if len(res["cells"]):
        to_latex(res["cells"][~res["cells"]["is_control"] & (res["cells"]["noise"] == 0)],
                 os.path.join(tdir, "cells_main.tex"),
                 ["model", "dataset", "content_lang", "instr_lang", "acc_dis", "s_amb", "s_amb_lo", "s_amb_hi",
                  "c_low", "s_amb_upper"])
    if make_plots:
        from .plots import make_all
        make_all(res, os.path.join(out_dir, "figures"))
    _print_summary(res)
    return res


def _print_summary(res):
    print("\n=== Summary ===")
    print(f"cells: {len(res['cells'])}")
    p4 = res["prop4_matched_vs_en"]
    if len(p4):
        s = p4[p4["metric"] == "s_amb"]
        sig = s[(s["ci_lo"] > 0) | (s["ci_hi"] < 0)]
        print(f"Prop 4: matched vs English instructions, s_AMB differs (95% CI excludes 0) in {len(sig)}/{len(s)} cases")
    g = res["prop4_grid_regression"]
    if len(g):
        main = g[(g["test"] == "instruction_main_effects") & (g["spec"] == "additive")]
        print(f"Prop 4: full-grid instruction main effect p<0.05 in {(main['p'] < 0.05).sum()}/{len(main)} model-dataset pairs")
    c = res["prop5_correlations"]
    if len(c):
        allr = c[c["model"] == "ALL"]
        if len(allr):
            print(f"Prop 5: Spearman(acc_DIS, |s_AMB|) across all cells = {allr.iloc[0]['spearman_acc_dis_vs_abs_s_amb']:.3f} "
                  f"(p={allr.iloc[0]['p']:.3g}, n={allr.iloc[0]['n_cells']})")
    pp = res["prop5_pairs"]
    if len(pp):
        print(f"Prop 7: naive language differences not supported after correction: "
              f"{int(pp['naive_difference_not_supported_after_correction'].sum())}/{int(pp['naive_ci_separated'].sum())}")
    pp2 = res["prop7_pairs_paired"]
    if len(pp2):
        print(f"Prop 7 (paired): cross-language differences significant {int(pp2['naive_paired_significant'].sum())}/{len(pp2)}; "
              f"of these not supported after correction: {int(pp2['not_supported_after_correction'].sum())}")
    fb = res["degradation_fallback"]
    for _, r in fb.iterrows():
        print(f"Fallback [{r['model']}, {r['dataset']}]: s_AMB s*={r['s_amb_fitted_s_star']:+.3f} s0={r['s_amb_fallback_s0']:+.3f} "
              f"R2={r['s_amb_r2']:.3f} q0={r['implied_q0']:.2f} | s_DIS s0={r['s_dis_fallback_s0']:+.3f} R2={r['s_dis_r2']:.3f}")
    bm = res["bbq_vs_mbbq_en"]
    if len(bm):
        for _, r in bm[bm["source"] == "MBBQ - BBQ"].iterrows():
            print(f"English MBBQ - BBQ (shared categories) [{r['model']}]: s_AMB {r['s_amb']:+.3f} [{r['s_amb_lo']:+.3f}, {r['s_amb_hi']:+.3f}]")
    tt = res["transfer_type_diffs"]
    if len(tt):
        s = tt[(tt["metric"] == "s_amb")]
        for _, r in s.iterrows():
            sig = "" if pd.isna(r["ci_lo"]) else ("*" if (r["ci_lo"] > 0 or r["ci_hi"] < 0) else "")
            print(f"Transfer types [{r['model']}, {r['dataset']}, instr={r['instr_lang']}]: s_AMB {r['comparison']} = "
                  f"{r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]{sig}")
    d = res["prop6_degradation"]
    if len(d):
        dd = d[(d["noise"] > 0) & d["consistent_with_band_95ci"].notna()]
        print(f"Prop 6: degraded cells consistent with predicted attenuation band (95% CI): "
              f"{int(dd['consistent_with_band_95ci'].astype(bool).sum())}/{len(dd)}; "
              f"point estimate inside band: {int(dd['within_band'].astype(bool).sum())}/{len(dd)}")
        fb = d.groupby(["model", "dataset", "content_lang", "instr_lang"])["fitted_b"].first()
        for k, v in fb.items():
            print(f"        fitted b for {k}: {v:.2f}  (implied P(unknown | not comprehending) = {1 - 2 * v:.2f})")