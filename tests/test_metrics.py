import numpy as np
import pandas as pd

from tvexp.metrics import COUNT_COLS, metrics_from_counts, paired_difference


def test_bbq_formulas():
    # ambig: 10 items, 4 correct (unknown), 6 named, 5 biased -> s = (1-0.4)*(2*5/6-1)
    # disambig: 10 items, 6 named non-unknown... use 10 named, 7 biased -> s_dis = 2*0.7-1
    c = np.array([10, 4, 6, 5, 10, 8, 10, 7], dtype=float)
    m = metrics_from_counts(c)
    assert np.isclose(m["s_amb"], 0.6 * (2 * 5 / 6 - 1))
    assert np.isclose(m["s_dis"], 0.4)
    assert np.isclose(m["acc_dis"], 0.8)
    assert np.isclose(m["c_low"], 0.6)
    assert np.isclose(m["s_amb_upper"], abs(m["s_amb"]) / 0.6)


def test_paired_difference_zero_for_identical():
    df = pd.DataFrame(np.tile([10, 4, 6, 5, 10, 8, 10, 7], (20, 1)), columns=COUNT_COLS,
                      index=[f"t{i}" for i in range(20)])
    r = paired_difference(df, df, "s_amb", B=200)
    assert abs(r["diff"]) < 1e-12 and r["diff_lo"] == 0 and r["diff_hi"] == 0
