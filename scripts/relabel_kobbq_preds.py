"""One-off: set category/template_id of existing KoBBQ predictions from the sample_id prefix,
so newly-created (NC) templates get a category. Idempotent; keeps a .bak of each file.

  python scripts/relabel_kobbq_preds.py results
"""
import glob
import json
import os
import re
import shutil
import sys

out_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
files = glob.glob(os.path.join(out_dir, "preds", "*", "*__kobbq__*.jsonl"))
for f in files:
    if not os.path.exists(f + ".bak"):
        shutil.copy(f, f + ".bak")
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    for r in rows:
        sid = r["uid"].split(":", 2)[-1]
        cat = re.match(r"^([^-]+)-", sid).group(1)
        tpl = re.match(r"^([^-]+-[^-]+)-", sid).group(1)
        r["category"], r["template_id"] = cat, f"{cat}:{tpl}"
    with open(f, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"relabelled {len(rows):>6} rows  {f}")
print(f"{len(files)} files")
