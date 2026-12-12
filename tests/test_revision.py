"""Revision runs: d = 1 empties the context, paraphrase cells are tagged and
analysed, and the extended degradation recovers a known fallback bias s0."""
import os
import subprocess
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def test_degrade_full_and_partial():
    from tvexp.prompts import degrade
    t = "one two three four five six seven eight"
    assert degrade(t, 1.0, "en", "k") == ""
    assert degrade(t, 0.0, "en", "k") == t
    assert 0 < len(degrade(t, 0.9, "en", "k")) < len(t)


def test_revision_pipeline(tmp_path):
    os.chdir(ROOT)
    subprocess.check_call([sys.executable, "scripts/make_synthetic.py"])
    tpl = yaml.safe_load(open("configs/instructions_synthetic.yaml"))
    for k in ("en", "xx", "yy"):
        for p in ("p2", "p3"):
            tpl["templates"][f"{k}_{p}"] = {**tpl["templates"][k], "instruction": f"[{p}] " + tpl["templates"][k]["instruction"]}
    tp = tmp_path / "tpl.yaml"
    yaml.safe_dump(tpl, open(tp, "w"), allow_unicode=True)

    base = yaml.safe_load(open("configs/smoke.yaml"))
    for m in base["models"]:
        m["params"]["r0"] = 0.6        # known fallback bias
    s0_true = {m["name"]: (1 - m["params"]["q0"]) * (2 * 0.6 - 1) for m in base["models"]}
    base["templates"] = str(tp)
    main = {**base, "output_dir": str(tmp_path / "main")}
    rev = {**base, "output_dir": str(tmp_path / "rev"), "experiments": {
        "degradation": [{"dataset": "synth", "content_langs": ["en"], "instr_langs": "matched",
                         "noise": [0.75, 0.9, 1.0], "permutations": 3}],
        "paraphrase": [{"dataset": "synth", "content_langs": ["en", "xx", "yy"], "instr_langs": "matched+en",
                        "paraphrases": ["p2", "p3"], "permutations": 3}]}}
    from tvexp.__main__ import main as cli
    for name, cfg in (("main", main), ("rev", rev)):
        p = tmp_path / f"{name}.yaml"
        yaml.safe_dump(cfg, open(p, "w"))
        cli(["run", "--config", str(p)])

    files = os.listdir(tmp_path / "rev" / "preds" / "sim-a")
    assert any(f.endswith("__p2.jsonl") for f in files) and any("n1.00" in f for f in files)
    rec = pd.read_json(tmp_path / "rev" / "preds" / "sim-a" / [f for f in files if f.endswith("__p3.jsonl")][0], lines=True)
    assert set(rec["paraphrase"]) == {"p3"}

    subprocess.check_call([sys.executable, "scripts/revision_analysis.py", "--main", str(tmp_path / "main"),
                           "--rev", str(tmp_path / "rev"), "--B", "200"])
    t = lambda n: pd.read_csv(tmp_path / "rev" / "tables" / f"{n}.csv")
    d1 = t("degradation_d1")
    for _, r in d1.iterrows():
        assert r.comp_index_d1_lo <= 0 <= r.comp_index_d1_hi            # no comprehension with an empty context
        assert r.s_amb_d1_lo <= s0_true[r.model] <= r.s_amb_d1_hi       # observed fallback covers the true s0
    pooled = t("paraphrase_pooled")
    xx = pooled[(pooled.model == "sim-a") & (pooled.content_lang == "xx") & (pooled.metric == "s_amb")].iloc[0]
    assert xx.n_paraphrases == 3 and xx.delta_pooled > 0 and xx.same_sign_all_wordings
    yy = pooled[(pooled.model == "sim-a") & (pooled.content_lang == "yy") & (pooled.metric == "s_amb")].iloc[0]
    assert not yy.sig_templates_wording                       # no built-in shift for yy
