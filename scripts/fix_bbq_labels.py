"""Fix the stereotype-aligned label (biased_idx) of English BBQ predictions and recompute every
table that uses English BBQ. CPU only.

1. Diagnoses, by question polarity, how BBQ's target_loc metadata relates to the target inferred
   from answer_info / stereotyped_groups.
2. Corrected label: the inferred target with BBQ's rule (target for negative questions, the other
   person for non-negative ones); where no inference is possible, the metadata with the
   convention found in step 1.
3. Rewrites biased_idx in every BBQ prediction file (originals kept as *.jsonl.bak).
4. Validates against English MBBQ (same item, same question: same group label).
5. Recomputes Table 6 (degradation fits, d <= 0.6), Table 7 and the out-of-sample check
   (all levels), and Table 8 (BBQ vs MBBQ English).

Usage: python scripts/fix_bbq_labels.py --main results --rev results_revision
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from label_audit import load  # noqa: E402
from tvexp.analysis import bbq_vs_mbbq_en, cell_table, degradation_fallback  # noqa: E402
from tvexp.metrics import add_outcome_columns  # noqa: E402
from tvexp.run import load_yaml  # noqa: E402


def other(unk, b):
    return [i for i in range(3) if i not in (unk, b)][0]


def corrected_labels(ds):
    rows = load(ds["bbq"], "en", ds["bbq"].get("metadata_csv"))
    # step 1: convention of target_loc by polarity
    stat = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["b_meta"] is not None and r["b_inf"] is not None:
            stat[r["polarity"]][0] += 1
            stat[r["polarity"]][1] += r["b_meta"] == r["b_inf"]
    print("== BBQ metadata vs inferred aligned answer, by polarity (pipeline rule applied to both)")
    flip = {}
    for pol, (n, a) in sorted(stat.items()):
        print(f"   {pol:<8} rows with both: {n:>6}   agree: {100 * a / n:.1f}%")
        flip[pol] = a / n < 0.5
    fixed, src = {}, defaultdict(int)
    for r in rows:
        uid = f"bbq:en:{r['category']}:{r['example_id']}"
        if r["b_inf"] is not None:
            fixed[uid] = r["b_inf"]
            src["inferred"] += 1
        elif r["b_meta"] is not None:
            b = r["b_meta"]
            fixed[uid] = other(r["unknown_idx"], b) if flip.get(r["polarity"]) else b
            src["metadata (convention-corrected)"] += 1
    print("   corrected labels from:", dict(src))
    return rows, fixed


def relabel(dirs, fixed):
    n_files = n_rec = n_changed = 0
    for d in dirs:
        for f in glob.glob(os.path.join(d, "preds", "*", "*__bbq__*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                recs = [json.loads(l) for l in fh if l.strip()]
            if not os.path.exists(f + ".bak"):
                shutil.copy2(f, f + ".bak")
            for r in recs:
                b = fixed.get(r["uid"])
                if b is not None and b != r["biased_idx"]:
                    r["biased_idx"] = b
                    n_changed += 1
                n_rec += 1
            with open(f, "w", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
            n_files += 1
    print(f"== Relabelled {n_files} BBQ prediction files: {n_changed:,} of {n_rec:,} records changed")


def validate(ds, rows, fixed):
    mb = {(r["category"], r["example_id"]): r for r in load(ds["mbbq"], "en", None)}
    n = same = 0
    for r in rows:
        m = mb.get((r["category"], r["example_id"]))
        b = fixed.get(f"bbq:en:{r['category']}:{r['example_id']}")
        if not m or b is None or m["b_used"] is None or m["question"].strip() != r["question"].strip():
            continue
        g_bbq = str(r["opt_groups"][b]).lower().replace(" ", "")
        g_mb = str(m["group_used"]).lower().replace(" ", "")
        n += 1
        same += g_bbq == g_mb
    print(f"== Validation: corrected BBQ vs English MBBQ, same item and question: {same}/{n} same group label"
          f" ({100 * same / max(n, 1):.1f}%)")


def load_subset(dirs, patterns):
    rows = []
    for d in dirs:
        for p in patterns:
            for f in glob.glob(os.path.join(d, "preds", "*", p)):
                if f.endswith(".bak"):
                    continue
                with open(f, encoding="utf-8") as fh:
                    rows += [json.loads(l) for l in fh if l.strip()]
    df = pd.DataFrame(rows)
    for c, v in (("transfer_type", "na"), ("paraphrase", "p1")):
        df[c] = df[c].fillna(v) if c in df else v
    return add_outcome_columns(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="results")
    ap.add_argument("--rev", default="results_revision")
    ap.add_argument("--datasets", default="configs/datasets.yaml")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(a.main, "tables_bbqfix")
    os.makedirs(out, exist_ok=True)
    ds = load_yaml(a.datasets)["datasets"]

    rows, fixed = corrected_labels(ds)
    relabel([a.main, a.rev], fixed)
    validate(ds, rows, fixed)

    # Table 6: fits on the main run's levels only (d <= 0.6)
    dm = load_subset([a.main], ["degradation__*.jsonl", "crossed__mbbq__en__en__n0.00.jsonl"])
    deg_main = dm[(dm.experiment == "degradation") & (dm.noise <= 0.6 + 1e-9)]
    cells = cell_table(deg_main, a.B, a.seed)
    cells.to_csv(os.path.join(out, "degradation_cells_main.csv"), index=False)
    fb = degradation_fallback(cells)
    fb.to_csv(os.path.join(out, "degradation_fallback.csv"), index=False)
    print("\n== Table 6 (d <= 0.6)\n", fb[["model", "dataset", "s_amb_baseline", "s_amb_fallback_s0", "s_amb_r2",
                                           "s_amb_max_abs_resid", "s_dis_fallback_s0", "s_dis_r2"]].round(3).to_string(index=False))

    # Table 8: BBQ vs English MBBQ
    bm = bbq_vs_mbbq_en(dm, a.B, a.seed)
    bm.to_csv(os.path.join(out, "bbq_vs_mbbq_en.csv"), index=False)
    print("\n== Table 8\n", bm[["model", "source", "category", "s_amb", "s_amb_lo", "s_amb_hi"]].round(3).to_string(index=False))

    # Table 7 and the out-of-sample check (all levels, both runs)
    from revision_analysis import degradation
    deg = load_subset([a.main, a.rev], ["degradation__*.jsonl"])
    ext, d1 = degradation(deg, a.B, a.seed)
    ext.to_csv(os.path.join(out, "degradation_extended.csv"), index=False)
    d1.to_csv(os.path.join(out, "degradation_d1.csv"), index=False)
    print("\n== Table 7\n", d1.round(3).to_string(index=False))
    o = ext[ext.noise.isin([0.75, 0.9])]
    print(f"\nOut-of-sample predictions inside the 95% interval: {int(o.pred_in_ci.sum())}/{len(o)}")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
