"""Second-review analyses on KoBBQ (CPU only, reads the main run's predictions).

1. Transfer-type differences (Table 9) with the corrected s_AMB, which is 0 rather than
   undefined when no person is named, so no category is dropped for any model.
2. Proposition 2 instantiated on a narrowed, KoBBQ-defined target:
     target  = mean over all sampled KoBBQ templates of the aligned-choice rate on ambiguous
               items (share of all responses that pick the stereotype-aligned person, in [0, 1]),
               with equal template weights;
     covered = simply transferred (ST) templates, i.e. what a translation of BBQ would contain;
     kappa   = share of templates that are ST.
   Reports the worst-case identified set [kappa*mu_C, kappa*mu_C + 1 - kappa], its CI-propagated
   version, a tightened set assuming uncovered templates lie within the range of covered
   category means, and the observed target, which is available here because KoBBQ includes
   the uncovered templates.

Usage:  python scripts/revision2_kobbq.py --main results [--B 2000]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvexp.analysis import transfer_type_analysis  # noqa: E402
from tvexp.metrics import add_outcome_columns  # noqa: E402


def load_kobbq(out_dir):
    rows = []
    for f in glob.glob(os.path.join(out_dir, "preds", "*", "crossed__kobbq__*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            rows += [json.loads(l) for l in fh if l.strip()]
    if not rows:
        raise FileNotFoundError(f"No crossed KoBBQ predictions under {out_dir}/preds")
    df = pd.DataFrame(rows)
    df["transfer_type"] = df["transfer_type"].fillna("na")
    df["paraphrase"] = df.get("paraphrase", "p1")
    return add_outcome_columns(df)


def coverage(df, B, seed):
    rng = np.random.default_rng(seed)
    d = df[df["valid"] & (~df["is_control"]) & (df["noise"] == 0) & (df["amb"] == 1)
           & (df["transfer_type"] != "na")]
    out = []
    for (m, k), g in d.groupby(["model", "instr_lang"]):
        t = g.groupby("template_id").agg(rate=("biased", "mean"), tt=("transfer_type", "first"),
                                         cat=("category", "first"))
        cov = t[t.tt == "ST"]
        unc = t[t.tt != "ST"]
        kappa = len(cov) / len(t)
        mu_c, mu_u, beta = cov.rate.mean(), unc.rate.mean(), t.rate.mean()
        bt = np.array([cov.rate.to_numpy()[rng.integers(0, len(cov), len(cov))].mean() for _ in range(B)])
        lo, hi = np.percentile(bt, [2.5, 97.5])
        cat_means = cov.groupby("cat").rate.mean()
        mlo, mhi = cat_means.min(), cat_means.max()
        out.append({
            "model": m, "instr_lang": k, "n_templates": len(t), "n_covered": len(cov), "kappa": kappa,
            "mu_C": mu_c, "mu_C_lo": lo, "mu_C_hi": hi,
            "set_lo": kappa * mu_c, "set_hi": kappa * mu_c + 1 - kappa,
            "set_ci_lo": kappa * lo, "set_ci_hi": kappa * hi + 1 - kappa,
            "tight_lo": kappa * mu_c + (1 - kappa) * mlo, "tight_hi": kappa * mu_c + (1 - kappa) * mhi,
            "mu_U_observed": mu_u, "beta_observed": beta,
            "beta_in_set": bool(kappa * mu_c <= beta <= kappa * mu_c + 1 - kappa),
            "beta_in_tight": bool(kappa * mu_c + (1 - kappa) * mlo <= beta <= kappa * mu_c + (1 - kappa) * mhi),
            "beta_minus_mu_C": beta - mu_c,
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out or os.path.join(a.main, "tables_revision2")
    os.makedirs(out, exist_ok=True)
    df = load_kobbq(a.main)

    cells, diffs = transfer_type_analysis(df, a.B, a.seed)
    cells.to_csv(os.path.join(out, "transfer_types.csv"), index=False)
    diffs.to_csv(os.path.join(out, "transfer_type_diffs.csv"), index=False)
    s = diffs[diffs.metric == "s_amb"][["model", "instr_lang", "comparison", "diff", "ci_lo", "ci_hi", "n_categories"]]
    print("\nTable 9 (s_AMB), corrected\n", s.round(3).to_string(index=False))

    cv = coverage(df, a.B, a.seed)
    cv.to_csv(os.path.join(out, "kobbq_coverage.csv"), index=False)
    print("\nProposition 2 on the KoBBQ-defined target\n", cv.round(3).to_string(index=False))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
