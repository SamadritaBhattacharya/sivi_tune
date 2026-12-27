"""Compare two saved runs on the same clips.

python -m scripts.compare_runs results/predictions_base.csv results/runB/predictions_B.csv results/runB
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

from sivi_stt.normalize import normalize_strict
from sivi_stt.scoring import bootstrap_wer_diff, score_rows, wer


def load_pair(path_a, path_b):
    """Both runs in the same clip order. Clips are matched by id, and must have the same text."""
    a, b = (pd.read_csv(p, keep_default_na=False) for p in (path_a, path_b))
    keys = ["condition", "clip"]
    both = a.merge(b[keys + ["ref", "hyp"]], on=keys, suffixes=("", "_b"), how="outer",
                   validate="one_to_one", indicator=True)
    if (both["_merge"] != "both").any() or (both["ref"] != both["ref_b"]).any():
        raise ValueError("The two runs do not cover the same clips")
    return both


def compare(both):
    """One row per condition, and one row per clip."""
    table, clips = [], []
    for condition, part in both.groupby("condition", sort=False):
        a = score_rows(part["ref"], part["hyp"], normalize_strict)
        b = score_rows(part["ref"], part["hyp_b"], normalize_strict)
        low, high = bootstrap_wer_diff(a, b, part["group"])
        errors = ["w_sub", "w_del", "w_ins"]
        ea, eb = a[errors].sum(axis=1), b[errors].sum(axis=1)
        words = a["w_ref"].sum()
        table.append({
            "condition": condition, "clips": len(part), "WER a": wer(a), "WER b": wer(b),
            "change": wer(b) - wer(a), "change low": low, "change high": high,
            "better": (eb < ea).sum(), "worse": (eb > ea).sum(), "same": (eb == ea).sum(),
            "correct a": (ea == 0).sum(), "correct b": (eb == 0).sum(),
            **{f"{e[2:]} {n}": r[e].sum() / words for n, r in (("a", a), ("b", b)) for e in errors},
        })
        clips.append(pd.DataFrame({
            "condition": condition, "clip": part["clip"].to_numpy(), "ref": a["ref"], "hyp_a": a["hyp"],
            "hyp_b": b["hyp"], "words": a["w_ref"], "errors_a": ea, "errors_b": eb}))
    return pd.DataFrame(table), pd.concat(clips, ignore_index=True)


def word_pairs(refs, hyps):
    """Wrong word pairs (reference, prediction), from the word alignment."""
    pairs = Counter()
    for ref, hyp in zip(refs, hyps):
        ref, hyp = ref.split(), hyp.split()
        pairs.update((ref[o.src_pos], hyp[o.dest_pos]) for o in Levenshtein.editops(ref, hyp) if o.tag == "replace")
    return pairs


def spoken_or_standard(refs, verbatims, hyps):
    """Where the as-spoken and standard transcripts differ by a word, which one did the model write?

    Only clips where both transcripts have the same number of words are used, so words can be matched by position.
    """
    counts = Counter({"standard": 0, "spoken": 0, "neither": 0})
    for ref, verbatim, hyp in zip(refs, verbatims, hyps):
        ref, verbatim, hyp = (normalize_strict(t).split() for t in (ref, verbatim, hyp))
        if len(ref) != len(verbatim):
            continue
        written = {}
        for op in Levenshtein.opcodes(ref, hyp):
            if op.src_end - op.src_start == op.dest_end - op.dest_start:
                written.update(zip(range(op.src_start, op.src_end), hyp[op.dest_start:op.dest_end]))
        for i, (standard, spoken) in enumerate(zip(ref, verbatim)):
            if standard != spoken:
                word = written.get(i)
                counts["standard" if word == standard else "spoken" if word == spoken else "neither"] += 1
    return dict(counts)


if __name__ == "__main__":
    path_a, path_b, out = sys.argv[1:4]
    both = load_pair(path_a, path_b)
    table, clips = compare(both)
    table.to_csv(Path(out) / "comparison.csv", index=False)
    clips.to_csv(Path(out) / "comparison_clips.csv", index=False)
    rows = []
    for condition, part in clips.groupby("condition", sort=False):
        a, b = (word_pairs(part["ref"], part[h]) for h in ("hyp_a", "hyp_b"))
        rows += [{"condition": condition, "correct": r, "written": h, "count a": a[r, h], "count b": b[r, h]}
                 for r, h in {k for c in (a, b) for k, _ in c.most_common(40)}]
    pd.DataFrame(rows).sort_values(["condition", "count b"], ascending=[True, False]).to_csv(
        Path(out) / "comparison_word_pairs.csv", index=False)
    natural = both[both["condition"] == "indicvoices anti_loop"]
    pd.DataFrame({n: spoken_or_standard(natural["ref"], natural["verbatim"], natural[h])
                  for n, h in (("a", "hyp"), ("b", "hyp_b"))}).to_csv(Path(out) / "comparison_spoken.csv")
    print(table.round(3).T.to_string())
