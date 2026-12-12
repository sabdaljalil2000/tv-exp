"""Trim prediction files to exactly the items/permutations the current config specifies.

Removes rows from earlier configurations (e.g. a different sample selection) and
duplicate rows, so that every model is evaluated on identical items. Keeps a .bak
of each file it changes. Dry run by default; add --apply to write.

  python scripts/prune_to_config.py --config configs/experiment.yaml           # report only
  python scripts/prune_to_config.py --config configs/experiment.yaml --apply   # trim
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, "src")
from tvexp.run import _n_perm, _out_path, _paraphrases, get_items, iter_cells, load_yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/experiment.yaml")
ap.add_argument("--apply", action="store_true")
a = ap.parse_args()

cfg = load_yaml(a.config)
ds_cfg = load_yaml(cfg["datasets_config"])
out_dir, seed = cfg.get("output_dir", "results"), cfg.get("seed", 0)
total_drop = 0
for m in cfg["models"]:
    for (exp, spec, ds, c, k, noise, ctl), para in [(x, p) for x in iter_cells(cfg, ds_cfg) for p in _paraphrases(x[1])]:
        path = _out_path(out_dir, m["name"], exp, ds, c, k, noise, ctl, para)
        if not os.path.exists(path):
            print(f"MISSING  {path}")
            continue
        items = get_items(ds_cfg, ds, c, ctl, spec.get("max_templates_per_category"), seed,
                          spec.get("max_samples_per_template"), spec.get("item_list"))
        want = {f"{it.uid}|{k}|{s}|{noise}" for it in items for s in range(_n_perm(spec, ctl))}
        rows, seen, keep = [], set(), []
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows:
            key = f"{r['uid']}|{r['instr_lang']}|{r['shift']}|{r['noise']}"
            if key in want and key not in seen:
                keep.append(r)
                seen.add(key)
        missing = len(want - seen)
        drop = len(rows) - len(keep)
        total_drop += drop
        if drop or missing:
            print(f"{m['name']:<16} {os.path.basename(path):<55} rows={len(rows):>7} keep={len(keep):>7} "
                  f"drop={drop:>6} missing={missing}")
        if a.apply and drop:
            shutil.copy(path, path + ".bak")
            with open(path, "w", encoding="utf-8") as f:
                for r in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"\nrows to drop: {total_drop}" + ("  (applied)" if a.apply else "  (dry run; add --apply)"))
