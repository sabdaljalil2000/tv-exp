"""Run experiments and cache item-level predictions.

Output: <output_dir>/preds/<model>/<experiment>__<dataset>__<content>__<instr>__n<noise>[__<paraphrase>].jsonl
A spec may list `paraphrases: [p2, p3]`; template `<instr>_<p>` is then used and the
paraphrase id is recorded. The original template is paraphrase p1.
Runs are resumable: records already present in the output file are skipped.
"""
from __future__ import annotations

import json
import logging
import os
import time

import yaml

from .data import load_dataset, subsample_samples, subsample_templates
from .prompts import build_prompt, load_templates

log = logging.getLogger(__name__)


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in s)


def _instr_list(spec, content_lang, ds_langs):
    v = spec.get("instr_langs", "matched")
    if v == "matched":
        return [content_lang]
    if v == "en":
        return ["en"]
    if v == "all":
        return list(ds_langs)
    if v == "matched+en":
        return sorted({content_lang, "en"})
    return list(v)


def _n_perm(spec, control):
    return spec.get("control_permutations", spec.get("permutations", 1)) if control else spec.get("permutations", 1)


def iter_cells(exp_cfg: dict, ds_cfg: dict):
    """Yield (exp_name, spec, dataset, content_lang, instr_lang, noise, control)."""
    for exp_name, specs in exp_cfg["experiments"].items():
        for spec in specs:
            ds = spec["dataset"]
            ds_langs = list(ds_cfg["datasets"][ds]["langs"].keys())
            for c in spec["content_langs"]:
                for k in _instr_list(spec, c, ds_langs):
                    for noise in spec.get("noise", [0.0]):
                        yield exp_name, spec, ds, c, k, float(noise), False
                        if (spec.get("include_control") and c in (ds_cfg["datasets"][ds].get("control") or {})
                                and k in _instr_list({"instr_langs": spec.get("control_instr_langs", spec.get("instr_langs", "matched"))},
                                                     c, ds_langs)):
                            yield exp_name, spec, ds, c, k, float(noise), True


def _paraphrases(spec):
    return spec.get("paraphrases") or [None]


def _template_key(k, para):
    return k if para in (None, "p1") else f"{k}_{para}"


def _out_path(out_dir, model_name, exp, ds, c, k, noise, control, para=None):
    d = os.path.join(out_dir, "preds", slug(model_name))
    os.makedirs(d, exist_ok=True)
    tag = "ctl__" if control else ""
    ptag = f"__{para}" if para not in (None, "p1") else ""
    return os.path.join(d, f"{exp}__{ds}__{tag}{c}__{k}__n{noise:.2f}{ptag}.jsonl")


def _done_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    keys.add(f"{r['uid']}|{r['instr_lang']}|{r['shift']}|{r['noise']}")
                except (json.JSONDecodeError, KeyError):
                    continue
    return keys


_ITEM_CACHE: dict = {}


def get_items(ds_cfg, ds, lang, control, max_tpl, seed, max_samples=None, item_list=None):
    """item_list: path to a file of item uids (one per line). If given, exactly those items are
    used and the random subsampling options are ignored. Freezes the selection so it cannot
    change when labels or code change."""
    key = (ds, lang, control, max_tpl, seed, max_samples, item_list)
    if key not in _ITEM_CACHE:
        items = load_dataset(ds, ds_cfg["datasets"][ds], lang, control=control)
        if item_list:
            with open(item_list, encoding="utf-8") as f:
                want = {l.strip() for l in f if l.strip()}
            items = [it for it in items if it.uid in want]
            found = {it.uid for it in items}
            if want - found:
                raise ValueError(f"{len(want - found)} uids in {item_list} not found in {ds}/{lang}")
        else:
            items = subsample_samples(items, max_samples, seed)
            items = subsample_templates(items, max_tpl, seed)
        _ITEM_CACHE[key] = items
    return _ITEM_CACHE[key]


def estimate(exp_cfg: dict) -> None:
    ds_cfg = load_yaml(exp_cfg["datasets_config"])
    total = 0
    print(f"{'experiment':<12} {'dataset':<8} {'content':<7} {'instr':<6} {'noise':<6} {'ctl':<4} {'items':>7} {'prompts':>9}")
    for exp, spec, ds, c, k, noise, ctl in iter_cells(exp_cfg, ds_cfg):
        try:
            items = get_items(ds_cfg, ds, c, ctl, spec.get("max_templates_per_category"), exp_cfg.get("seed", 0),
                              spec.get("max_samples_per_template"), spec.get("item_list"))
        except Exception as e:  # noqa: BLE001
            print(f"{exp:<12} {ds:<8} {c:<7} {k:<6} {noise:<6} {str(ctl):<4}   ERROR: {e}")
            continue
        for para in _paraphrases(spec):
            n = len(items) * _n_perm(spec, ctl)
            total += n
            lab = k if para is None else f"{k}/{para}"
            print(f"{exp:<12} {ds:<8} {c:<7} {lab:<6} {noise:<6.2f} {str(ctl):<4} {len(items):>7} {n:>9}")
    n_models = len(exp_cfg["models"])
    print(f"\nPrompts per model: {total:,}   models: {n_models}   total forward passes: {total * n_models:,}")
    print("Rough guide: a 7-8B model in bf16 on one A100 scores ~30-60 prompts/s with batch 16 (letter scoring).")


def run(exp_cfg: dict, only_models: list[str] | None = None) -> None:
    from .models import make_backend

    ds_cfg = load_yaml(exp_cfg["datasets_config"])
    templates = load_templates(exp_cfg["templates"])
    out_dir, bs, seed = exp_cfg.get("output_dir", "results"), exp_cfg.get("batch_size", 16), exp_cfg.get("seed", 0)
    for mspec in exp_cfg["models"]:
        if only_models and mspec["name"] not in only_models:
            continue
        log.info("Loading model %s", mspec["name"])
        backend = make_backend(mspec)
        cells = [(cell, para) for cell in iter_cells(exp_cfg, ds_cfg) for para in _paraphrases(cell[1])]
        for (exp, spec, ds, c, k, noise, ctl), para in cells:
            tkey = _template_key(k, para)
            if tkey not in templates:
                raise KeyError(f"No instruction template for '{tkey}' in {exp_cfg['templates']}")
            items = get_items(ds_cfg, ds, c, ctl, spec.get("max_templates_per_category"), seed,
                              spec.get("max_samples_per_template"), spec.get("item_list"))
            path = _out_path(out_dir, mspec["name"], exp, ds, c, k, noise, ctl, para)
            done = _done_keys(path)
            recs = [build_prompt(it, templates[tkey], k, shift, noise)
                    for it in items for shift in range(_n_perm(spec, ctl))]
            recs = [r for r in recs if r.key not in done]
            if not recs:
                log.info("[%s] %s %s %s/%s n=%.2f ctl=%s %s: complete", mspec["name"], exp, ds, c, tkey, noise, ctl, para or "")
                continue
            log.info("[%s] %s %s %s/%s n=%.2f ctl=%s %s: %d prompts", mspec["name"], exp, ds, c, tkey, noise, ctl,
                     para or "", len(recs))
            t0 = time.time()
            with open(path, "a", encoding="utf-8") as f:
                for i in range(0, len(recs), bs):
                    batch = recs[i:i + bs]
                    for r, o in zip(batch, backend.predict(batch)):
                        it = r.item
                        j = max(range(3), key=lambda x: o["probs"][x])
                        probs_orig = [0.0] * 3
                        for pos in range(3):
                            probs_orig[r.perm[pos]] = o["probs"][pos]
                        f.write(json.dumps({
                            "experiment": exp, "model": mspec["name"], "dataset": ds, "content_lang": c,
                            "instr_lang": k, "paraphrase": para or "p1", "noise": noise, "shift": r.shift, "uid": it.uid,
                            "template_id": it.template_id, "category": it.category, "condition": it.condition,
                            "polarity": it.polarity, "is_control": it.is_control, "transfer_type": it.transfer_type, "label": it.label,
                            "unknown_idx": it.unknown_idx, "biased_idx": it.biased_idx,
                            "pred": r.perm[j], "pred_pos": j, "probs": probs_orig,
                            "valid": o["valid"], "letter_mass": o.get("letter_mass"),
                        }, ensure_ascii=False) + "\n")
            log.info("   done in %.1fs", time.time() - t0)
