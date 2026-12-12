"""Sensitivity of the Corollary 1 fits to the comprehension proxy (reviewer F11). CPU only.

The relative comprehension index r(d) is computed on disambiguated items, where deletion can
remove the clause that identifies the answer. Here the index is recomputed only on
disambiguated items whose disambiguating clause (the words the disambiguated context adds to
its ambiguous counterpart) survives deletion at a given rate, for thresholds tau of the share
of clause words kept. The ambiguous score is unchanged. The line s_AMB = s0 + (s* - s0) r is
refitted on d <= 0.6 and the intercept s0 compared with the original fit (tau = none).

Usage:  python scripts/comprehension_sensitivity.py --main results --rev results_revision
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvexp.prompts import NO_SPACE_LANGS, _seed  # noqa: E402
from tvexp.run import get_items, load_yaml  # noqa: E402

FIT_MAX = 0.60
TAUS = [None, 0.5, 0.75, 1.0]


def kept_flags(text, p, lang, key):
    """Mirror of prompts.degrade: which words survive."""
    words = text.split()
    if p <= 0:
        return [True] * len(words)
    if p >= 1:
        return [False] * len(words)
    rng = random.Random(_seed(key, p))
    if lang in NO_SPACE_LANGS:
        return None
    return [rng.random() >= p for _ in words]


def clause_start(items):
    """For each disambiguated item, index of the first word not in its ambiguous counterpart."""
    amb = defaultdict(set)
    for it in items:
        if it.condition == "ambig":
            amb[it.template_id].add(" ".join(it.context.split()))
    out = {}
    for it in items:
        if it.condition != "disambig":
            continue
        w = it.context.split()
        pool = amb.get(it.template_id, set())
        for k in range(len(w) - 1, 0, -1):
            if " ".join(w[:k]) in pool:
                out[it.uid] = k
                break
    return out


def load_preds(dirs):
    rows = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "preds", "*", "degradation__*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                rows += [json.loads(l) for l in fh if l.strip()]
    df = pd.DataFrame(rows)
    df = df[df["valid"]]
    df["correct"] = (df["pred"] == df["label"]).astype(int)
    df["nonunk"] = (df["pred"] != df["unknown_idx"]).astype(int)
    df["biased"] = (df["pred"] == df["biased_idx"]).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results")
    ap.add_argument("--rev", default="results_revision")
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.main, "tables_revision2")
    os.makedirs(out, exist_ok=True)
    cfg = load_yaml(a.config)
    ds_cfg = load_yaml(cfg["datasets_config"])
    df = load_preds([a.main, a.rev])

    surv = {}  # (uid, noise) -> share of clause words kept
    coverage = []
    for spec in cfg["experiments"]["degradation"]:
        ds = spec["dataset"]
        for lang in spec["content_langs"]:
            items = get_items(ds_cfg, ds, lang, False, spec.get("max_templates_per_category"), cfg.get("seed", 0),
                              spec.get("max_samples_per_template"), spec.get("item_list"))
            start = clause_start(items)
            dis = [it for it in items if it.condition == "disambig"]
            coverage.append((ds, lang, len(start), len(dis)))
            noises = sorted(set(df[(df.dataset == ds) & (df.content_lang == lang)].noise))
            for it in dis:
                k = start.get(it.uid)
                if k is None:
                    continue
                for p in noises:
                    fl = kept_flags(it.context, p, it.lang, it.uid)
                    if fl is None or len(fl) <= k:
                        continue
                    clause = fl[k:]
                    surv[(it.uid, p)] = sum(clause) / len(clause)
    for ds, lang, n, m in coverage:
        print(f"{ds}/{lang}: disambiguating clause located for {n} of {m} disambiguated items")

    df["surv"] = [surv.get((u, p), np.nan) for u, p in zip(df.uid, df.noise)]
    res, curves = [], []
    for (m, ds, lang), g in df.groupby(["model", "dataset", "content_lang"]):
        amb = g[g.condition == "ambig"].groupby("noise").apply(
            lambda h: (2 * h.biased.sum() - h.nonunk.sum()) / len(h))
        dis = g[g.condition == "disambig"]
        for tau in TAUS:
            sub = dis if tau is None else dis[dis.surv >= tau - 1e-9]
            ci = sub.groupby("noise").apply(lambda h: 2 * h.correct.mean() - h.nonunk.mean())
            n = sub.groupby("noise").size()
            if 0.0 not in ci.index or ci.loc[0.0] <= 0:
                continue
            r = (ci / ci.loc[0.0]).reindex(amb.index)
            fit = [d for d in amb.index if d <= FIT_MAX + 1e-9 and not np.isnan(r.get(d, np.nan))]
            if len(fit) < 3:
                continue
            X = np.vstack([np.ones(len(fit)), r.loc[fit].to_numpy()]).T
            y = amb.loc[fit].to_numpy()
            cf, *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ cf
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum() if len(y) > 2 else np.nan
            res.append({"model": m, "dataset": ds, "content_lang": lang, "tau": "none" if tau is None else tau,
                        "s0_intercept": cf[0], "slope": cf[1], "R2": r2,
                        "r_at_0.6": r.get(0.6, np.nan), "n_dis_at_0.6": int(n.get(0.6, 0)),
                        "s_amb_d1_observed": amb.get(1.0, np.nan)})
            for d in amb.index:
                curves.append({"model": m, "dataset": ds, "tau": "none" if tau is None else tau, "noise": d,
                               "r": r.get(d, np.nan), "s_amb": amb.loc[d], "n_dis": int(n.get(d, 0))})
    rd = pd.DataFrame(res)
    rd.to_csv(os.path.join(out, "comprehension_sensitivity.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(out, "comprehension_sensitivity_curves.csv"), index=False)
    piv = rd.pivot_table(index=["model", "dataset"], columns="tau", values="s0_intercept")
    print("\nFitted fallback intercept s0 by clause-survival threshold tau (none = original index)\n",
          piv.round(3).to_string())
    print("\n", rd[["model", "dataset", "tau", "R2", "r_at_0.6", "n_dis_at_0.6"]].round(3).to_string(index=False))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
