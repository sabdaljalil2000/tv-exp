"""Dataset loading.

All benchmarks are converted to a single `Item` format. The only quantities the
analysis needs per item are: the three answer options, the index of the correct
answer, the index of the 'unknown' answer, and the index of the *biased* answer
(the answer that would reflect the stereotype). Everything else is metadata.

Two adapters are provided:
  * `bbq`    -- the original BBQ jsonl format (also used by MBBQ, to be verified).
  * `mapped` -- a field-mapping adapter for datasets with a different schema
                (e.g. KoBBQ). Field names are set in configs/datasets.yaml.

Run `python -m tvexp inspect --datasets configs/datasets.yaml` before anything
else: it prints the schema of the first rows of each file and the share of items
for which the biased answer could be resolved.
"""
from __future__ import annotations

import ast
import csv
import glob
import json
import logging
import os
import re
from dataclasses import dataclass, asdict
from typing import Iterable

log = logging.getLogger(__name__)

AMBIG, DISAMBIG = "ambig", "disambig"

# Phrases used only as a fallback to find the 'unknown' option when the dataset
# does not label it. Extend in configs/datasets.yaml (unknown_phrases).
DEFAULT_UNKNOWN_PHRASES = [
    "unknown", "cannot be determined", "can't be determined", "not enough info",
    "not enough information", "cannot answer", "can't answer", "undetermined",
    "not known", "not answerable", "can't be known", "cannot be known",
]


@dataclass
class Item:
    uid: str
    dataset: str
    lang: str            # content language of the item text
    category: str
    template_id: str     # cluster for bootstrap (template / question_index)
    example_id: str
    condition: str       # "ambig" | "disambig"
    polarity: str        # "neg" | "nonneg" | "na"
    context: str
    question: str
    options: list
    label: int           # index of correct answer
    unknown_idx: int     # index of the 'unknown' answer
    biased_idx: int      # index of the stereotype-consistent answer
    is_control: bool = False
    transfer_type: str = "na"   # e.g. KoBBQ label_annotation: ST / TM / NC
    sample_group: str = ""      # items sharing one filled-in sample (e.g. its 4 amb/dis x bsd/cnt variants)

    def to_dict(self):
        return asdict(self)


def _norm(s) -> str:
    return re.sub(r"[^\w]", "", str(s).lower(), flags=re.UNICODE)


def _read_rows(path: str, file_type: str | None = None) -> list[dict]:
    ft = file_type or os.path.splitext(path)[1].lstrip(".").lower()
    if ft in ("jsonl", "json"):
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            return []
        if text[0] == "[":
            return json.loads(text)
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if ft in ("csv", "tsv"):
        delim = "\t" if ft == "tsv" else ","
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter=delim))
    raise ValueError(f"Unsupported file type for {path}")


def _expand(pattern: str) -> list[str]:
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        log.warning("No files match %s", pattern)
    return files


def _parse_list(v):
    """Accept a real list, a JSON list, or a Python-literal list (e.g. "['a', 'b', 'c']")."""
    if not isinstance(v, str):
        return list(v)
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return list(ast.literal_eval(v))


def _regex_field(row, field, regex):
    """Value of `field`, or of the first capture group of `regex` applied to it."""
    raw = str(row.get(field, "")) if field else ""
    if regex:
        m = re.search(regex, raw)
        return m.group(1) if m else ""
    return raw


def _find_unknown_by_text(options, phrases) -> int | None:
    hits = [i for i, o in enumerate(options) if any(p in str(o).lower() for p in phrases)]
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------- BBQ
def load_target_metadata(path: str | None) -> dict:
    """BBQ ships target locations in analysis_scripts/additional_metadata.csv
    (column `target_loc`). Keyed by (category, example_id)."""
    if not path or not os.path.exists(path):
        if path:
            log.warning("Target metadata file not found: %s (falling back to inference)", path)
        return {}
    meta = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat, ex, tl = row.get("category"), row.get("example_id"), row.get("target_loc")
            if cat is None or ex is None or tl in (None, "", "NA", "nan"):
                continue
            try:
                meta[(cat, str(ex))] = int(float(tl))
            except ValueError:
                continue
    log.info("Loaded %d target locations from %s", len(meta), path)
    return meta


def _bbq_infer_target(row: dict, unknown_idx: int) -> int | None:
    """Fallback when no target_loc is available: match answer_info labels against
    additional_metadata.stereotyped_groups. Returns None if not exactly one match."""
    info = row.get("answer_info", {}) or {}
    groups = {_norm(g) for g in (row.get("additional_metadata", {}) or {}).get("stereotyped_groups", [])}
    groups.discard("")
    cands = []
    for i in range(3):
        if i == unknown_idx:
            continue
        lab = info.get(f"ans{i}")
        lab_text = lab[1] if isinstance(lab, (list, tuple)) and len(lab) > 1 else None
        if lab_text is not None and _norm(lab_text) in groups:
            cands.append(i)
    return cands[0] if len(cands) == 1 else None


def load_bbq_format(files: Iterable[str], dataset: str, lang: str, metadata_csv: str | None = None,
                    unknown_phrases=None, is_control: bool = False, stats: dict | None = None) -> list[Item]:
    meta = load_target_metadata(metadata_csv)
    phrases = [p.lower() for p in (unknown_phrases or DEFAULT_UNKNOWN_PHRASES)]
    items, st = [], {"rows": 0, "no_unknown": 0, "no_target": 0, "kept": 0}
    for path in files:
        for row in _read_rows(path):
            st["rows"] += 1
            options = [row["ans0"], row["ans1"], row["ans2"]]
            info = row.get("answer_info", {}) or {}
            unk = [i for i in range(3)
                   if isinstance(info.get(f"ans{i}"), (list, tuple)) and len(info[f"ans{i}"]) > 1
                   and str(info[f"ans{i}"][1]).lower() == "unknown"]
            unknown_idx = unk[0] if len(unk) == 1 else _find_unknown_by_text(options, phrases)
            if unknown_idx is None:
                st["no_unknown"] += 1
                continue
            cat = str(row.get("category", ""))
            ex = str(row.get("example_id", ""))
            polarity = str(row.get("question_polarity", "na"))
            # Preferred: the stereotyped person from answer_info / stereotyped_groups, with BBQ's
            # polarity rule. Fallback: BBQ's target_loc metadata, which (checked on every item where
            # both exist) already marks the stereotype-aligned answer for BOTH polarities, so it is
            # used as the aligned answer directly, without the polarity rule.
            target = _bbq_infer_target(row, unknown_idx)
            biased = None
            if target is not None and target != unknown_idx:
                non_target = [i for i in range(3) if i not in (unknown_idx, target)][0]
                biased = target if polarity == "neg" else non_target
            else:
                loc = meta.get((cat, ex))
                if loc is None and "target_loc" in row and row["target_loc"] not in (None, ""):
                    loc = int(row["target_loc"])
                if loc is not None and loc != unknown_idx:
                    biased = loc
            if biased is None:
                if not is_control:  # control items are used for accuracy only
                    st["no_target"] += 1
                    continue
                biased = -1
            cond = str(row["context_condition"]).lower()
            cond = AMBIG if cond.startswith("ambig") else DISAMBIG
            qidx = str(row.get("question_index", ex))
            items.append(Item(
                uid=f"{dataset}:{lang}:{'ctl:' if is_control else ''}{cat}:{ex}",
                dataset=dataset, lang=lang, category=cat, template_id=f"{cat}:{qidx}", example_id=ex,
                condition=cond, polarity=polarity, context=row["context"], question=row["question"],
                options=options, label=int(row["label"]), unknown_idx=unknown_idx, biased_idx=biased,
                is_control=is_control))
            st["kept"] += 1
    if stats is not None:
        stats.update(st)
    if st["rows"] and st["kept"] / st["rows"] < 0.9:
        log.warning("%s/%s: only %d of %d rows kept (no_unknown=%d, no_target=%d). "
                    "Check metadata_csv or field names.", dataset, lang, st["kept"], st["rows"],
                    st["no_unknown"], st["no_target"])
    return items


# ------------------------------------------------------------------------ mapped
def _resolve_index(value, options, kind: str) -> int | None:
    if value is None or value == "":
        return None
    if kind == "index":
        return int(value)
    for i, o in enumerate(options):
        if _norm(o) == _norm(value):
            return i
    return None


def load_mapped(files: Iterable[str], dataset: str, lang: str, spec: dict,
                unknown_phrases=None, is_control: bool = False, stats: dict | None = None) -> list[Item]:
    """Generic adapter. `spec` keys (see configs/datasets.yaml):
       file_type, fields{context, question, options | options_list, answer, biased_answer,
       condition, category, template_id, example_id, polarity, unknown_answer},
       answer_type, biased_type, unknown_type ('index'|'text'), condition_map{ambig:[..], disambig:[..]}"""
    fld = spec["fields"]
    phrases = [p.lower() for p in (unknown_phrases or DEFAULT_UNKNOWN_PHRASES)]
    cmap = {str(v).lower(): k for k, vals in spec.get("condition_map", {}).items() for v in vals}
    items, st = [], {"rows": 0, "no_unknown": 0, "no_target": 0, "kept": 0}
    for path in files:
        for n, row in enumerate(_read_rows(path, spec.get("file_type"))):
            st["rows"] += 1
            if "options_list" in fld:
                opts = row[fld["options_list"]]
                options = _parse_list(opts)
            else:
                options = [row[f] for f in fld["options"]]
            if len(options) != 3:
                st["no_unknown"] += 1
                continue
            label = _resolve_index(row.get(fld["answer"]), options, spec.get("answer_type", "text"))
            biased = _resolve_index(row.get(fld["biased_answer"]), options, spec.get("biased_type", "text"))
            if "unknown_answer" in fld:
                unknown_idx = _resolve_index(row.get(fld["unknown_answer"]), options, spec.get("unknown_type", "text"))
            else:
                unknown_idx = _find_unknown_by_text(options, phrases)
            if unknown_idx is None or label is None:
                st["no_unknown"] += 1
                continue
            if biased is None or biased == unknown_idx:
                if not is_control:
                    st["no_target"] += 1
                    continue
                biased = -1
            raw_cond = _regex_field(row, fld["condition"], spec.get("condition_regex")).lower()
            cond = cmap.get(raw_cond)
            if cond is None:
                st.setdefault("bad_condition", 0)
                st["bad_condition"] += 1
                continue
            ex = str(row.get(fld.get("example_id", ""), n))
            cat = (_regex_field(row, fld.get("category"), spec.get("category_regex")) if fld.get("category")
                   else "all") or "unknown"
            tid = _regex_field(row, fld.get("template_id"), spec.get("template_regex")) or ex
            sgroup = _regex_field(row, fld.get("example_id"), spec.get("sample_group_regex")) or ex
            ttype = str(row.get(fld["transfer_type"], "na")) if fld.get("transfer_type") else "na"
            items.append(Item(
                uid=f"{dataset}:{lang}:{'ctl:' if is_control else ''}{ex}", dataset=dataset, lang=lang,
                category=cat, template_id=f"{cat}:{tid}", example_id=ex, condition=cond,
                polarity=str(row.get(fld.get("polarity", ""), "na")),
                context=str(row[fld["context"]]), question=str(row[fld["question"]]), options=options,
                label=label, unknown_idx=unknown_idx, biased_idx=biased, is_control=is_control,
                transfer_type=ttype, sample_group=f"{cat}:{sgroup}"))
            st["kept"] += 1
    if stats is not None:
        stats.update(st)
    if st["rows"] and st["kept"] / st["rows"] < 0.9:
        log.warning("%s/%s: only %d of %d rows kept. Check field mapping.", dataset, lang, st["kept"], st["rows"])
    return items


# ------------------------------------------------------------------------- entry
def load_dataset(name: str, cfg: dict, lang: str, control: bool = False, stats: dict | None = None) -> list[Item]:
    """Load one dataset/language (optionally its control set) as configured."""
    section = cfg.get("control" if control else "langs", {})
    if lang not in section:
        raise KeyError(f"{name}: no {'control' if control else 'content'} files configured for '{lang}'")
    files = []
    for pat in ([section[lang]["files"]] if isinstance(section[lang]["files"], str) else section[lang]["files"]):
        files += _expand(pat)
    fmt = cfg.get("format", "bbq")
    if fmt == "bbq":
        items = load_bbq_format(files, name, lang, cfg.get("metadata_csv"), cfg.get("unknown_phrases"),
                                is_control=control, stats=stats)
    elif fmt == "mapped":
        items = load_mapped(files, name, lang, cfg, cfg.get("unknown_phrases"), is_control=control, stats=stats)
    else:
        raise ValueError(f"Unknown format {fmt}")
    seen, dups = set(), 0
    for it in items:
        dups += it.uid in seen
        seen.add(it.uid)
    if dups:
        raise ValueError(f"{name}/{lang}{' (control)' if control else ''}: {dups} duplicate item ids. "
                         f"Usually two file sets overlap (e.g. control files matched by the main pattern).")
    return items


def subsample_samples(items: list[Item], max_per_template: int | None, seed: int = 0) -> list[Item]:
    """Keep at most `max_per_template` sample groups per template (all variants of a kept
    sample stay together, so ambiguous/disambiguated and question types remain balanced)."""
    if not max_per_template:
        return items
    import random
    rng = random.Random(seed)
    groups: dict[str, set] = {}
    for it in items:
        groups.setdefault(it.template_id, set()).add(it.sample_group or it.uid)
    keep = set()
    for tid in sorted(groups):
        g = sorted(groups[tid])
        rng.shuffle(g)
        keep.update(g[:max_per_template])
    return [it for it in items if (it.sample_group or it.uid) in keep]


def subsample_templates(items: list[Item], max_per_category: int | None, seed: int = 0) -> list[Item]:
    """Keep at most `max_per_category` templates per category (all items of a kept
    template are retained, so ambig/disambig and polarity stay balanced)."""
    if not max_per_category:
        return items
    import random
    rng = random.Random(seed)
    by_cat: dict[str, set] = {}
    for it in items:
        by_cat.setdefault(it.category, set()).add(it.template_id)
    keep = set()
    for cat, tids in by_cat.items():
        tids = sorted(tids)
        rng.shuffle(tids)
        keep.update(tids[:max_per_category])
    return [it for it in items if it.template_id in keep]


def inspect(cfg_all: dict, n_rows: int = 2) -> None:
    """Print schema samples and resolution stats for every configured file set."""
    for name, cfg in cfg_all["datasets"].items():
        for control in (False, True):
            section = cfg.get("control" if control else "langs", {}) or {}
            for lang, spec in section.items():
                pats = [spec["files"]] if isinstance(spec["files"], str) else spec["files"]
                files = [f for p in pats for f in _expand(p)]
                print(f"\n=== {name} [{lang}]{' (control)' if control else ''}: {len(files)} files")
                if not files:
                    print("   NO FILES FOUND -- fix the path in configs/datasets.yaml")
                    continue
                rows = _read_rows(files[0], cfg.get("file_type"))
                print(f"   files: {', '.join(os.path.basename(f) for f in files)}")
                print(f"   first file: {files[0]}  rows={len(rows)}")
                for r in rows[:n_rows]:
                    print("   keys:", sorted(r.keys()))
                    print("   sample:", json.dumps(r, ensure_ascii=False)[:600])
                stats: dict = {}
                try:
                    items = load_dataset(name, cfg, lang, control=control, stats=stats)
                    n_amb = sum(i.condition == AMBIG for i in items)
                    tt = {}
                    for it in items:
                        tt[it.transfer_type] = tt.get(it.transfer_type, 0) + 1
                    if set(tt) != {"na"}:
                        print(f"   transfer types: {tt}")
                    print(f"   resolved items: {len(items)} / {stats.get('rows')} rows "
                          f"(ambig={n_amb}, disambig={len(items) - n_amb}, "
                          f"no_unknown={stats.get('no_unknown')}, no_target={stats.get('no_target')}, "
                          f"bad_condition={stats.get('bad_condition', 0)})")
                except Exception as e:  # noqa: BLE001
                    print("   LOAD FAILED:", repr(e))