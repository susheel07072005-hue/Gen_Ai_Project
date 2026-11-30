"""Agreement between automatic marks and human marks."""
from __future__ import annotations

import numpy as np
from scipy import stats


def band(marks: float, max_marks: float, n_bands: int = 4) -> int:
    f = 0.0 if max_marks <= 0 else marks / max_marks
    return min(n_bands - 1, int(f * n_bands))


def quadratic_kappa(a: list[int], b: list[int], n: int = 4) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return float("nan")
    O = np.zeros((n, n))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / (n - 1) ** 2 for j in range(n)] for i in range(n)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    denom = (W * E).sum()
    return float("nan") if denom == 0 else float(1 - (W * O).sum() / denom)


def compare(auto: list[float], human: list[float], max_marks: list[float]) -> dict:
    """Pearson, Spearman, mean absolute error (marks and % of max), band QWK."""
    auto_a, hum_a, mx = map(np.asarray, (auto, human, max_marks))
    n = len(auto_a)
    if n < 3:
        return {"n": n, "note": "need at least 3 graded answers"}
    const = np.ptp(auto_a) == 0 or np.ptp(hum_a) == 0
    pear = float("nan") if const else float(stats.pearsonr(auto_a, hum_a)[0])
    spear = float("nan") if const else float(stats.spearmanr(auto_a, hum_a)[0])
    return {
        "n": n,
        "pearson": pear,
        "spearman": spear,
        "mae_marks": float(np.mean(np.abs(auto_a - hum_a))),
        "mae_pct": float(np.mean(np.abs(auto_a - hum_a) / mx) * 100),
        "qwk_bands": quadratic_kappa(
            [band(a, m) for a, m in zip(auto_a, mx)],
            [band(h, m) for h, m in zip(hum_a, mx)],
        ),
    }
