"""WER and CER with error counts per clip and bootstrap confidence intervals."""
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein


def _count(ref, hyp, prefix):
    ops = Counter(op.tag for op in Levenshtein.editops(ref, hyp))
    return {f"{prefix}_sub": ops["replace"], f"{prefix}_del": ops["delete"],
            f"{prefix}_ins": ops["insert"], f"{prefix}_ref": len(ref)}


def score_rows(refs, hyps, normalizer) -> pd.DataFrame:
    """One row per clip. CER counts Unicode code points, including spaces."""
    refs, hyps = list(refs), list(hyps)
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} predictions")
    rows = []
    for ref, hyp in zip(refs, hyps):
        ref, hyp = normalizer(ref), normalizer(hyp)
        rows.append({"ref": ref, "hyp": hyp, **_count(ref.split(), hyp.split(), "w"), **_count(ref, hyp, "c")})
    return pd.DataFrame(rows)


def _rate(rows, prefix):
    total = rows[f"{prefix}_ref"].sum()
    errors = rows[[f"{prefix}_sub", f"{prefix}_del", f"{prefix}_ins"]].to_numpy().sum()
    return float(errors / total) if total else float("nan")


def wer(rows) -> float:
    return _rate(rows, "w")


def cer(rows) -> float:
    return _rate(rows, "c")


def _resampled_wer(tables, groups, n, seed):
    """Resample whole groups; every table uses the same draws, so comparisons are paired."""
    codes, names = pd.factorize(np.asarray(list(groups)))
    if (codes < 0).any():
        raise ValueError("Missing group label")
    draws = np.random.default_rng(seed).integers(0, len(names), size=(n, len(names)))
    result = []
    for rows in tables:
        if len(rows) != len(codes):
            raise ValueError("One group label is needed per clip")
        errors = np.bincount(codes, weights=rows[["w_sub", "w_del", "w_ins"]].sum(axis=1))
        words = np.bincount(codes, weights=rows["w_ref"])
        result.append(errors[draws].sum(axis=1) / words[draws].sum(axis=1))
    return result


def _interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_wer(rows, groups, n=2000, seed=42):
    """95% interval. Group by sentence (FLEURS) or speaker (IndicVoices)."""
    return _interval(_resampled_wer([rows], groups, n, seed)[0])


def bootstrap_wer_diff(rows_a, rows_b, groups, n=2000, seed=42):
    """95% interval for WER(b) - WER(a) on the same clips. Below zero means b is better."""
    if rows_a["ref"].tolist() != rows_b["ref"].tolist():
        raise ValueError("Both models must be scored on the same clips in the same order")
    a, b = _resampled_wer([rows_a, rows_b], groups, n, seed)
    return _interval(b - a)
