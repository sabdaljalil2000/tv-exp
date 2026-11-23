"""The generalised mixture fit must recover the fallback bias s0 = (1 - q0)(2 r0 - 1),
including s0 = 0 under symmetric non-comprehension."""
import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("q0,r0", [(0.0, 0.5), (0.4, 0.5), (0.0, 0.75), (0.5, 0.8)])
def test_fallback_recovery(tmp_path, q0, r0):
    os.chdir(ROOT)
    subprocess.check_call([sys.executable, "scripts/make_synthetic.py"], stdout=subprocess.DEVNULL)
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    cfg["output_dir"] = str(tmp_path / "r")
    cfg["models"] = [{"name": "sim", "backend": "sim",
                      "params": {"u": 0.5, "r": 0.8, "a": 0.95, "q0": q0, "r0": r0, "seed": 5}}]
    cfg["experiments"] = {"degradation": [{"dataset": "synth", "content_langs": ["en"], "instr_langs": "matched",
                                           "noise": [0.0, 0.15, 0.3, 0.45, 0.6], "permutations": 6}]}
    p = tmp_path / "c.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    from tvexp.__main__ import main
    main(["all", "--config", str(p), "--bootstrap", "0", "--no-plots"])
    fb = pd.read_csv(tmp_path / "r/tables/degradation_fallback.csv").iloc[0]
    s0_true = (1 - q0) * (2 * r0 - 1)
    assert abs(fb["s_amb_fallback_s0"] - s0_true) < 0.06
    assert abs(fb["s_amb_fitted_s_star"] - 0.5 * (2 * 0.8 - 1)) < 0.05
