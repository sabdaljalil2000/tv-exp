"""End-to-end: synthetic data -> simulated models -> analysis. Checks that the
analysis recovers the effects built into the simulator."""
import os
import shutil
import subprocess
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_end_to_end(tmp_path):
    os.chdir(ROOT)
    subprocess.check_call([sys.executable, "scripts/make_synthetic.py"])
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    cfg["output_dir"] = str(tmp_path / "res")
    cfgp = tmp_path / "smoke.yaml"
    yaml.safe_dump(cfg, open(cfgp, "w"))
    from tvexp.__main__ import main
    main(["all", "--config", str(cfgp), "--bootstrap", "200", "--no-plots"])
    t = lambda n: pd.read_csv(tmp_path / "res" / "tables" / f"{n}.csv")

    cells = t("cells")
    a = cells[(cells.model == "sim-a") & (cells.experiment == "crossed") & (~cells.is_control) & (cells.noise == 0)]
    s_en = a[(a.content_lang == "en") & (a.instr_lang == "en")].s_amb.item()
    s_yy = a[(a.content_lang == "yy") & (a.instr_lang == "yy")].s_amb.item()
    # comprehension en=1.0, yy=0.45 -> s_yy ~ 0.45 * s_en
    assert abs(s_yy / s_en - 0.45) < 0.15

    p4 = t("prop4_matched_vs_en")
    xx = p4[(p4.model == "sim-a") & (p4.content_lang == "xx") & (p4.metric == "s_amb")]
    assert xx.diff_matched_minus_en.item() > 0 and xx.ci_lo.item() > 0  # built-in instr shift for xx

    deg = t("prop6_degradation")
    d = deg[(deg.noise > 0) & deg.consistent_with_band_95ci.notna()]
    assert d.consistent_with_band_95ci.astype(bool).mean() >= 0.75
    # fitted b recovers the simulator's b = (1 - q0) / 2
    fa = deg[deg.model == "sim-a"].fitted_b.iloc[0]
    fb = deg[deg.model == "sim-b"].fitted_b.iloc[0]
    assert abs(fa - (1 - 0.3333) / 2) < 0.1 and abs(fb - 0.5) < 0.1
