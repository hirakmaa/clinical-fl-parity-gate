import os

import numpy as np
import pandas as pd
import pytest

from paths import CSV_DIR, OUTPUTS
from parity_gate import holm, parity_gate


def test_holm_matches_hand_calculation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_clear_parity_gap_and_unresolved():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=25)
    noise = (noise - noise.mean()) / noise.std(ddof=1)
    out = parity_gate({"same": 0.002 * noise, "worse": 0.1 + 0.002 * noise, "noisy": 0.2 * noise},
                      lift=0.3, delta=0.02, n_eval=1000)
    assert [r["verdict"] for r in out] == ["PARITY", "GAP", "UNRESOLVED"]
    assert out[2]["records_needed"] > 1000


def test_signal_cap_and_invalid_designs():
    d = {"a": np.linspace(-0.001, 0.001, 10)}
    assert parity_gate(d, lift=0.05, delta=0.02, n_eval=100)[0]["margin"] == pytest.approx(0.01)
    assert parity_gate(d, lift=0.0, delta=0.02, n_eval=100)[0]["verdict"] == "INVALID"
    assert parity_gate(d, lift=0.3, delta=0.02, n_eval=100, design_ok=False)[0]["verdict"] == "INVALID"
    assert parity_gate(d, lift=0.3, delta=0.02, n_eval=100, control=d["a"])[0]["reason"] == "margin too wide"


def test_reproduces_the_64_published_verdicts():
    runs = pd.read_csv(os.path.join(CSV_DIR, "main_split_level_results.csv"))
    table = pd.read_csv(os.path.join(OUTPUTS, "verdicts_64_comparisons.csv"))
    assert len(table) == 64
    for (cohort, metric), q in table.groupby(["Dataset", "Metric"]):
        p = runs[runs.Dataset == cohort].pivot_table(index=["Seed", "Repetition", "Fold"], columns="Model", values=metric)
        got = parity_gate({(a, b): (p[a] - p[b]).values for a, b in zip(q.A, q.B)},
                          lift=q.lift.iloc[0], delta=q.Margin.iloc[0], n_eval=1000)
        assert [r["verdict"] for r in got] == list(q.verdict)
