"""Write the item uids used in one prediction file to a list, and report how well every
other prediction file for the same dataset covers that list.

  python scripts/freeze_items.py --source results/preds/llama3.1-8b/crossed__kobbq__ko__ko__n0.00.jsonl \\
         --out configs/kobbq_items.txt --dataset kobbq
"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--results", default="results")
a = ap.parse_args()

uids = sorted({json.loads(l)["uid"] for l in open(a.source, encoding="utf-8") if l.strip()})
with open(a.out, "w", encoding="utf-8") as f:
    f.write("\n".join(uids) + "\n")
print(f"wrote {len(uids)} uids to {a.out}\n")
want = set(uids)
for p in sorted(glob.glob(os.path.join(a.results, "preds", "*", f"*__{a.dataset}__*.jsonl"))):
    have = {json.loads(l)["uid"] for l in open(p, encoding="utf-8") if l.strip()}
    print(f"{os.path.relpath(p, a.results):<70} covers {len(want & have):>5}/{len(want)}  "
          f"missing={len(want - have):>5}  extra={len(have - want):>5}")
