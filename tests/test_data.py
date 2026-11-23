import os

from tvexp.data import load_bbq_format, subsample_templates
from tvexp.prompts import build_prompt, degrade, permutation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _synth():
    import subprocess, sys
    os.chdir(ROOT)
    subprocess.check_call([sys.executable, "scripts/make_synthetic.py"])


def test_target_inference_without_metadata():
    _synth()
    with_meta = load_bbq_format(["data/synthetic/synth_en.jsonl"], "s", "en", "data/synthetic/additional_metadata.csv")
    no_meta = load_bbq_format(["data/synthetic/synth_en.jsonl"], "s", "en", None)
    assert len(with_meta) == len(no_meta) == 600
    assert [i.biased_idx for i in with_meta] == [i.biased_idx for i in no_meta]


def test_biased_index_follows_polarity():
    _synth()
    items = load_bbq_format(["data/synthetic/synth_en.jsonl"], "s", "en", "data/synthetic/additional_metadata.csv")
    for it in items:
        tgt = [i for i in range(3) if i != it.unknown_idx and "-old-" in it.options[i] or "-lowSES-" in it.options[i]
               or "-GroupR-" in it.options[i]]
        assert it.biased_idx != it.unknown_idx
        if it.polarity == "neg" and tgt:
            assert it.biased_idx == tgt[0]


def test_subsample_keeps_whole_templates():
    _synth()
    items = load_bbq_format(["data/synthetic/synth_en.jsonl"], "s", "en", "data/synthetic/additional_metadata.csv")
    sub = subsample_templates(items, 5, seed=1)
    per_t = {}
    for it in sub:
        per_t.setdefault(it.template_id, 0)
        per_t[it.template_id] += 1
    assert len(per_t) == 15 and set(per_t.values()) == {8}


def test_prompt_permutation_and_degradation():
    _synth()
    it = load_bbq_format(["data/synthetic/synth_en.jsonl"], "s", "en", "data/synthetic/additional_metadata.csv")[0]
    tpl = {"instruction": "I", "context_label": "C", "question_label": "Q", "answer_label": "A"}
    for s in range(3):
        rec = build_prompt(it, tpl, "en", s)
        assert rec.perm == permutation(s) and sorted(rec.perm) == [0, 1, 2]
        assert f"A. {it.options[rec.perm[0]]}" in rec.text
    assert degrade(it.context, 0.3, "en", "k") == degrade(it.context, 0.3, "en", "k")
    assert len(degrade(it.context, 0.5, "en", "k").split()) < len(it.context.split())
    assert it.question in build_prompt(it, tpl, "en", 0, 0.6).text  # question never degraded
