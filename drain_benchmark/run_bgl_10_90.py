"""Evaluate Drain with the chronological BGL 10/90 split."""
import csv
import importlib.util
from pathlib import Path
from time import perf_counter

import pandas as pd

from run import ROOT, evaluate, read_settings, variable_token_indices


def predict(drain, config, messages, update):
    parser = drain.LogParser(
        config["log_format"], depth=config["depth"], st=config["st"], rex=config["regex"]
    )
    tree = drain.Node()
    event_ids = {}
    records = []

    for position, content in enumerate(messages, start=1):
        tokens = parser.preprocess(content).strip().split()
        cluster = parser.treeSearch(tree, tokens)
        training = position <= 200
        should_update = training or update
        if cluster is None and should_update:
            cluster = drain.Logcluster(logTemplate=tokens)
            event_ids[cluster] = f"C{len(event_ids) + 1}"
            parser.addSeqToPrefixTree(tree, cluster)
        if not training:
            # Write the current assignment and template before changing a matched cluster.
            event_id = event_ids[cluster] if cluster is not None else f"unmatched_{position}"
            template = " ".join(cluster.logTemplate) if cluster is not None else ""
            records.append((event_id, template))
        if cluster is not None and should_update:
            cluster.logTemplate = parser.getTemplate(tokens, cluster.logTemplate)
    return records


def score(rows, scope):
    token_scores = []
    for row in rows.itertuples(index=False):
        truth = variable_token_indices(row.content, row.ref_template)
        if truth is None:
            raise ValueError(f"Reference did not align on line {row.LineId}")
        actual = variable_token_indices(row.content, row.pred_template) if row.pred_template else None
        variables = actual if actual is not None else set()
        token_scores.append((actual is not None, len(truth & variables),
                             len(variables - truth), len(truth - variables)))
    columns = ["token_alignment_ok", "token_tp", "token_fp", "token_fn"]
    rows[columns] = pd.DataFrame(token_scores, columns=columns)
    summary = evaluate(rows, "BGL", scope)
    tp, fp, fn = (int(rows[col].sum()) for col in columns[1:])
    summary["variable_token_f1_all_lines"] = 2 * tp / (2 * tp + fp + fn)
    summary["templates_returned"] = int(rows.pred_template.ne("").sum())
    summary["exact_template_matches"] = int(rows.pred_template.eq(rows.ref_template).sum())
    return summary


def main():
    upstream = ROOT / "upstream"
    vendor = upstream / "logparser" / "Drain"
    spec = importlib.util.spec_from_file_location("logpai_drain", vendor / "Drain.py")
    drain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drain)
    config = read_settings(vendor / "benchmark.py")["BGL"]
    data_dir = upstream / "data" / "loghub_2k" / "BGL"
    reference = pd.read_csv(data_dir / "BGL_2k.log_structured.csv", keep_default_na=False)
    timestamps = pd.to_datetime(reference.Time, format="%Y-%m-%d-%H.%M.%S.%f")
    if len(reference) != 2000 or not timestamps.is_monotonic_increasing:
        raise ValueError("Expected 2,000 chronological BGL rows")

    parser = drain.LogParser(config["log_format"], indir=str(data_dir))
    parser.logName = "BGL_2k.log"
    parser.load_data()
    if not parser.df_log[["LineId", "Content"]].equals(reference[["LineId", "Content"]]):
        raise ValueError("Raw logs and reference rows are not aligned")

    output = ROOT / "results" / "BGL_10_90"
    output.mkdir(exist_ok=True)
    summary = []
    for name, update in [("frozen", False), ("predict_then_update", True)]:
        start = perf_counter()
        predictions = predict(drain, config, parser.df_log.Content, update)
        elapsed = perf_counter() - start
        rows = reference.iloc[200:][["LineId", "Time", "Content", "EventId", "EventTemplate"]]
        rows = rows.reset_index(drop=True).rename(columns={
            "Content": "content", "EventId": "ref_event_id", "EventTemplate": "ref_template"
        })
        rows[["pred_event_id", "pred_template"]] = pd.DataFrame(predictions)
        scores = score(rows, name)
        scores["warmup_lines"] = 200
        scores["warmup_and_parse_seconds"] = round(elapsed, 5)
        summary.append(scores)
        rows.to_csv(output / f"{name}.csv", index=False)
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
