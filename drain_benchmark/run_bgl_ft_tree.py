"""Fit NetManAIOps FT-tree on BGL's chronological head, then match the frozen tail."""
import importlib
import os
import re
import subprocess
import sys

import pandas as pd

from run import ROOT
from run_bgl_10_90 import score


SOURCE = ROOT / "upstream" / "NetManAIOps-LogParse" / "ft_tree"
RESULT = ROOT / "results" / "BGL_10_90"


def render_features(content, features):
    return re.sub(r"\S+", lambda token: token[0] if token[0] in features else "<*>", content)


def main():
    output = RESULT / "traditional" / "FT-tree"
    output.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(
        ROOT / "upstream" / "data" / "loghub_2k" / "BGL" / "BGL_2k.log_structured.csv",
        keep_default_na=False,
    )
    tail = pd.read_csv(RESULT / "frozen.csv", keep_default_na=False)
    if reference.LineId.tolist() != list(range(1, 2001)) or tail.LineId.tolist() != list(range(201, 2001)):
        raise ValueError("Unexpected BGL chronological split")
    if tail.content.tolist() != reference.Content.iloc[200:].tolist():
        raise ValueError("Frozen baseline and FT-tree test messages differ")

    train = output / "train_content_200.log"
    train.write_text("\n".join(reference.Content.iloc[:200]) + "\n")
    middle = output / "features_by_template.txt"
    frequencies = output / "feature_frequency_order.txt"
    subprocess.run([
        sys.executable, "-W", "ignore::SyntaxWarning", str(SOURCE / "main_train.py"),
        "-train_log_path", str(train),
        "-out_seq_path", str(output / "train_template_ids.txt"),
        "-templates", str(output / "train_ordered_features.txt"),
        "-fre_word_path", str(frequencies),
        "-middle_templates", str(middle),
        "-short_threshold", "1",
        "-match_model", "1",
    ], cwd=output, env={**os.environ, "PYTHONHASHSEED": "0"}, check=True)
    sys.path.insert(0, str(SOURCE))
    ft = importlib.import_module("matchTemplate")
    matcher = ft.Match({
        "template_path": str(middle), "fre_word_path": str(frequencies),
        "match_model": 1, "CUTTING_PERCENT": 0.3, "NO_CUTTING": 1, "leaf_num": 5,
    })
    learned = dict(matcher.tag_template_dir)
    learned_frequency = tuple(matcher.words_frequency)

    rows = tail[["LineId", "Time", "content", "ref_event_id", "ref_template"]].copy()
    results = []
    for row in rows.itertuples(index=False):
        event_id, features = matcher.match(row.content, match_model=1)
        if event_id:
            results.append((f"FT{event_id}", render_features(row.content, set(features.split())),
                            features))
        else:
            results.append((f"unmatched_{row.LineId}", "", ""))
    assert matcher.tag_template_dir == learned
    assert tuple(matcher.words_frequency) == learned_frequency
    rows[["pred_event_id", "pred_template", "matched_features"]] = pd.DataFrame(results)
    assert set(rows.loc[rows.pred_template.ne(""), "pred_event_id"]) <= {
        f"FT{key}" for key in learned
    }

    stats = score(rows, "frozen")
    stats.update(method="FT-tree", assignment="native read-only match", warmup_lines=200,
                 learned_templates=len(learned), api_cost_usd=0, outer_wrappers_removed=0)
    pd.DataFrame(learned.items(), columns=["EventId", "Features"]).to_csv(
        output / "training_templates.csv", index=False
    )
    rows.to_csv(output / "aligned_predictions.csv", index=False)
    summary = pd.DataFrame([stats])
    summary.to_csv(output / "summary.csv", index=False)
    for path in [RESULT / "traditional" / "summary.csv", RESULT / "model_comparison.csv"]:
        existing = pd.read_csv(path)
        combined = pd.concat([existing[existing.method.ne("FT-tree")],
                              summary.reindex(columns=existing.columns)], ignore_index=True)
        combined.to_csv(path, index=False)
    print(summary[["method", "ri", "variable_token_f1_all_lines", "templates_returned",
                   "token_aligned_lines", "exact_template_matches", "learned_templates"]].to_string(index=False))


if __name__ == "__main__":
    main()
