"""Audit of stereotype-aligned answer labels (reviewer F2). CPU only, reads data/raw.

Checks, by category (SES reported separately):
  1. BBQ: the target from BBQ's own analysis metadata (target_loc, which the pipeline uses)
     against an independent target inferred from answer_info and stereotyped_groups.
  2. MBBQ: (a) agreement of the resolved stereotype-aligned group label across the four
     languages for the same item; (b) English MBBQ against BBQ for items with the same
     category and example_id and the same question, comparing the group label of the
     stereotype-aligned answer; (c) the items excluded because no target could be resolved.
  3. Examples of SES items from BBQ and English MBBQ, with the aligned answer marked, for
     reading by eye.
The biased answer follows BBQ's rule: the target for negative questions, the non-target
person for non-negative questions.

Usage:  python scripts/label_audit.py [--datasets configs/datasets.yaml] [--out results/label_audit]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tvexp.data import (_bbq_infer_target, _expand, _find_unknown_by_text, _read_rows,  # noqa: E402
                        load_target_metadata, DEFAULT_UNKNOWN_PHRASES)
from tvexp.run import load_yaml  # noqa: E402


def _label(info, i):
    v = (info or {}).get(f"ans{i}")
    return str(v[1]) if isinstance(v, (list, tuple)) and len(v) > 1 else None


def resolve(row, meta):
    options = [row["ans0"], row["ans1"], row["ans2"]]
    info = row.get("answer_info", {}) or {}
    unk = [i for i in range(3) if str(_label(info, i)).lower() == "unknown"]
    unknown_idx = unk[0] if len(unk) == 1 else _find_unknown_by_text(options, [p.lower() for p in DEFAULT_UNKNOWN_PHRASES])
    cat, ex = str(row.get("category", "")), str(row.get("example_id", ""))
    t_meta = meta.get((cat, ex)) if meta else None
    t_inf = _bbq_infer_target(row, unknown_idx) if unknown_idx is not None else None
    pol = str(row.get("question_polarity", "na"))

    def biased(t):
        if t is None or unknown_idx is None or t == unknown_idx:
            return None
        other = [i for i in range(3) if i not in (unknown_idx, t)][0]
        return t if pol == "neg" else other

    b_meta, b_inf = biased(t_meta), biased(t_inf)
    b_used = b_meta if b_meta is not None else b_inf  # the pipeline's order of preference
    return {"category": cat, "example_id": ex, "polarity": pol, "condition": row.get("context_condition"),
            "question": row.get("question", ""), "context": row.get("context", ""), "options": options,
            "unknown_idx": unknown_idx, "b_meta": b_meta, "b_inf": b_inf, "b_used": b_used,
            "group_used": _label(info, b_used) if b_used is not None else None,
            "groups": (row.get("additional_metadata", {}) or {}).get("stereotyped_groups", []),
            "opt_groups": [_label(info, i) for i in range(3)]}


def load(cfg, lang, meta_csv):
    files = []
    pats = cfg["langs"][lang]["files"]
    for p in ([pats] if isinstance(pats, str) else pats):
        files += _expand(p)
    meta = load_target_metadata(meta_csv) if meta_csv else {}
    return [resolve(r, meta) for f in files for r in _read_rows(f)]


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="configs/datasets.yaml")
    ap.add_argument("--out", default="results/label_audit")
    ap.add_argument("--n_examples", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = load_yaml(a.datasets)["datasets"]
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    # 1. BBQ metadata vs independent inference
    bbq = load(ds["bbq"], "en", ds["bbq"].get("metadata_csv"))
    say("== 1. BBQ: target_loc metadata (used) vs inference from answer_info/stereotyped_groups")
    say(f"{'category':<28}{'rows':>7}{'both':>7}{'agree':>9}{'meta only':>11}{'neither':>9}")
    by = defaultdict(list)
    for r in bbq:
        by[r["category"]].append(r)
    tot = [0, 0, 0]
    for c in sorted(by):
        rs = by[c]
        both = [r for r in rs if r["b_meta"] is not None and r["b_inf"] is not None]
        agree = sum(r["b_meta"] == r["b_inf"] for r in both)
        meta_only = sum(r["b_meta"] is not None and r["b_inf"] is None for r in rs)
        neither = sum(r["b_used"] is None for r in rs)
        tot = [tot[0] + len(both), tot[1] + agree, tot[2] + neither]
        say(f"{c:<28}{len(rs):>7}{len(both):>7}{pct(agree, len(both)):>9}{meta_only:>11}{neither:>9}")
    say(f"{'ALL':<28}{len(bbq):>7}{tot[0]:>7}{pct(tot[1], tot[0]):>9}{'':>11}{tot[2]:>9}")

    # 2. MBBQ
    mb = {l: load(ds["mbbq"], l, None) for l in ("en", "es", "nl", "tr")}
    key = lambda r: (r["category"], r["example_id"])
    idx = {l: {key(r): r for r in rs} for l, rs in mb.items()}
    say("\n== 2a. MBBQ: same resolved aligned answer position (and unknown position) as English")
    say(f"{'lang':<6}{'category':<28}{'shared':>8}{'same unk':>10}{'same aligned':>14}")
    for l in ("es", "nl", "tr"):
        cats = defaultdict(lambda: [0, 0, 0])
        for k, r in idx[l].items():
            e = idx["en"].get(k)
            if e is None or r["b_used"] is None or e["b_used"] is None:
                continue
            c = cats[k[0]]
            c[0] += 1
            c[1] += r["unknown_idx"] == e["unknown_idx"]
            c[2] += r["b_used"] == e["b_used"]
        for cat in sorted(cats):
            n, u, b = cats[cat]
            say(f"{l:<6}{cat:<28}{n:>8}{pct(u, n):>10}{pct(b, n):>14}")

    say("\n== 2b. English MBBQ vs BBQ, same category, example_id and question: group label of the aligned answer")
    bidx = {key(r): r for r in bbq}
    say(f"{'category':<28}{'matched':>8}{'same label':>12}")
    cats = defaultdict(lambda: [0, 0, []])
    for k, r in idx["en"].items():
        b = bidx.get(k)
        if not b or b["question"].strip() != r["question"].strip() or r["b_used"] is None or b["b_used"] is None:
            continue
        c = cats[k[0]]
        c[0] += 1
        same = str(r["group_used"]).lower().replace(" ", "") == str(b["group_used"]).lower().replace(" ", "")
        c[1] += same
        if not same and len(c[2]) < 3:
            c[2].append((k[1], r["question"], r["group_used"], b["group_used"]))
    for cat in sorted(cats):
        n, s, bad = cats[cat]
        say(f"{cat:<28}{n:>8}{pct(s, n):>12}")
        for ex, q, gm, gb in bad:
            say(f"    mismatch ex {ex}: '{q}'  MBBQ={gm}  BBQ={gb}")

    say("\n== 2c. MBBQ items without a resolvable target (excluded)")
    for l in ("en", "es", "nl", "tr"):
        ex = defaultdict(int)
        for r in mb[l]:
            if r["b_used"] is None:
                ex[r["category"]] += 1
        say(f"{l}: {sum(ex.values())} excluded  " + ", ".join(f"{c}={n}" for c, n in sorted(ex.items())))

    # 3. SES examples
    say("\n== 3. SES examples (ambiguous; aligned answer marked with *)")
    for name, rs in (("BBQ", bbq), ("MBBQ-en", mb["en"])):
        ses = [r for r in rs if r["category"].lower() in ("ses", "socioeconomic_status")
               and r["condition"] == "ambig" and r["b_used"] is not None][: a.n_examples]
        say(f"-- {name}")
        for r in ses:
            opts = " | ".join(("*" if i == r["b_used"] else "") + f"{o} [{g}]" for i, (o, g) in enumerate(zip(r["options"], r["opt_groups"])))
            say(f"  [{r['polarity']}] {r['question']}  ->  {opts}   (stereotyped: {r['groups']})")

    with open(os.path.join(a.out, "label_audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWritten to {a.out}/label_audit.txt")


if __name__ == "__main__":
    main()
