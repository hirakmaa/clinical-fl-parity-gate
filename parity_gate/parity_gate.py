"""Parity Gate (Algorithm 3): PARITY / GAP / UNRESOLVED / INVALID for paired cross-validation results.

    from parity_gate import parity_gate
    parity_gate({"C-MLP - FedAvg": diffs}, lift=0.29, delta=0.02, n_eval=202944, control=control_diffs)

diffs: reference score minus candidate score on each outer split, same splits and same training records.
lift:  mean reference score minus chance (prevalence for PR-AUC, 0 for MCC).
"""
import numpy as np
from scipy import stats


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def _tests(d, margin, test_train_ratio):
    d = np.asarray(d, float)
    nu = len(d) - 1
    mean = d.mean()
    se = max(d.std(ddof=1) * np.sqrt(1 / len(d) + test_train_ratio), 1e-12)
    p_tost = max(stats.t.sf((mean + margin) / se, nu), stats.t.sf((margin - mean) / se, nu))
    p_diff = 2 * stats.t.sf(abs(mean) / se, nu)
    return mean, se, nu, p_tost, p_diff


def parity_gate(contrasts, lift, delta, n_eval, control=None, lam=0.2, alpha=0.05,
                test_train_ratio=0.25, design_ok=True):
    """Return one dict per contrast. design_ok must be False if training records differ between
    models, the test fold was used before scoring, or a class-weighting mismatch is unchecked."""
    if not design_ok:
        return [{"contrast": k, "verdict": "INVALID", "reason": "design"} for k in contrasts]
    margin = min(delta, lam * lift)
    if margin <= 0:
        return [{"contrast": k, "verdict": "INVALID", "reason": "reference model has no lift"} for k in contrasts]
    if control is not None and _tests(control, margin, test_train_ratio)[3] < alpha:
        return [{"contrast": k, "verdict": "INVALID", "reason": "margin too wide"} for k in contrasts]
    res = [_tests(d, margin, test_train_ratio) for d in contrasts.values()]
    p_tost, p_diff = holm([r[3] for r in res]), holm([r[4] for r in res])
    out = []
    for name, (mean, se, nu, _, _), pt, pd_ in zip(contrasts, res, p_tost, p_diff):
        half = stats.t.ppf(1 - alpha / 2, nu) * se
        row = {"contrast": name, "difference": mean, "ci": (mean - half, mean + half),
               "margin": margin, "p_tost": pt, "p_difference": pd_}
        if pt < alpha:
            row["verdict"] = "PARITY"
        elif pd_ < alpha:
            row["verdict"] = "GAP"
        else:
            row["verdict"] = "UNRESOLVED"
            k = (stats.t.ppf(1 - alpha, nu) + stats.t.ppf(0.90, nu)) * se / margin
            row["records_needed"] = int(np.ceil(n_eval * k * k))
        out.append(row)
    return out
