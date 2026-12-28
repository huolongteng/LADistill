"""Run pinned LogPAI Drain on seven public LogHub-2K domains."""
import ast
import csv
import importlib.util
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import comb
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parent
REVISION = "d9d4180784cde9afef990eeeb458591011933f9b"
UPSTREAM = f"https://raw.githubusercontent.com/logpai/logparser/{REVISION}/"
DOMAINS = ("BGL", "HDFS", "Hadoop", "HPC", "Linux", "Proxifier", "Zookeeper")


def download(relative_path):
    destination = ROOT / "upstream" / relative_path
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(UPSTREAM + relative_path, timeout=30) as response:
            payload = response.read()
        destination.write_bytes(payload)
    return destination


def read_settings(path):
    tree = ast.parse(path.read_text())
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "benchmark_settings"
            for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("Upstream benchmark settings were not found")


@lru_cache(maxsize=None)
def template_pattern(template):
    parts = re.split(r"(<\*>|\s+)", template.strip())
    return re.compile(
        "".join(
            "(.*?)" if part == "<*>" else r"\s+" if part.isspace() else re.escape(part)
            for part in parts
        )
    )


def variable_token_indices(content, template):
    matched = template_pattern(template).fullmatch(content)
    if matched is None:
        return None
    spans = [matched.span(i) for i in range(1, len(matched.groups()) + 1)]
    return {
        i
        for i, token in enumerate(re.finditer(r"\S+", content))
        if any(start < end and token.start() < end and start < token.end()
               for start, end in spans)
    }


def evaluate(rows, domain, scope):
    reference = Counter(rows.ref_event_id)
    predicted = Counter(rows.pred_event_id)
    joint = Counter(zip(rows.ref_event_id, rows.pred_event_id))
    total_pairs = comb(len(rows), 2)
    same_reference = sum(comb(n, 2) for n in reference.values())
    same_predicted = sum(comb(n, 2) for n in predicted.values())
    tp_pairs = sum(comb(n, 2) for n in joint.values())
    aligned = rows[rows.token_alignment_ok]
    token_tp = int(aligned.token_tp.sum())
    token_fp = int(aligned.token_fp.sum())
    token_fn = int(aligned.token_fn.sum())
    token_denominator = 2 * token_tp + token_fp + token_fn
    return {
        "domain": domain,
        "scope": scope,
        "lines": len(rows),
        "ri": 1 - (same_reference + same_predicted - 2 * tp_pairs) / total_pairs,
        "pair_f1": 2 * tp_pairs / (same_reference + same_predicted),
        "variable_token_f1": 2 * token_tp / token_denominator if token_denominator else None,
        "variable_token_tp": token_tp,
        "variable_token_fp": token_fp,
        "variable_token_fn": token_fn,
        "token_aligned_lines": len(aligned),
        "token_alignment_coverage": len(aligned) / len(rows),
        "reference_templates": len(reference),
        "predicted_templates": len(predicted),
    }


def load_aligned(reference, prediction):
    options = {"usecols": ["LineId", "Content", "EventId", "EventTemplate"],
               "dtype": str, "keep_default_na": False}
    truth = pd.read_csv(reference, **options).rename(
        columns={"Content": "reference_content", "EventId": "ref_event_id",
                 "EventTemplate": "ref_template"}
    )
    output = pd.read_csv(prediction, **options).rename(
        columns={"Content": "content", "EventId": "pred_event_id",
                 "EventTemplate": "pred_template"}
    )
    if len(truth) != 2000 or len(output) != 2000:
        raise ValueError(f"Expected 2,000 lines: {reference}, {prediction}")
    rows = truth.merge(output, on="LineId", validate="one_to_one")
    if len(rows) != len(truth) or not (rows.reference_content == rows.content).all():
        raise ValueError(f"Line IDs and contents do not align: {reference}")
    if (rows[["ref_event_id", "pred_event_id"]] == "").any().any():
        raise ValueError(f"Missing event ID: {reference}")
    token_results = []
    for row in rows.itertuples(index=False):
        expected = variable_token_indices(row.content, row.ref_template)
        actual = variable_token_indices(row.content, row.pred_template)
        aligned = expected is not None and actual is not None
        token_results.append((
            expected is not None, actual is not None, aligned,
            len(expected & actual) if aligned else 0,
            len(actual - expected) if aligned else 0,
            len(expected - actual) if aligned else 0,
        ))
    columns = ["ref_token_alignment_ok", "pred_token_alignment_ok", "token_alignment_ok",
               "token_tp", "token_fp", "token_fn"]
    rows[columns] = pd.DataFrame(token_results, columns=columns)
    return rows.drop(columns="reference_content")


def main():
    paths = ["logparser/Drain/Drain.py", "logparser/Drain/benchmark.py", "LICENSE.md"]
    for domain in DOMAINS:
        prefix = f"data/loghub_2k/{domain}/{domain}_2k.log"
        paths.extend([prefix, prefix + "_structured.csv"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        downloaded = dict(zip(paths, pool.map(download, paths)))

    spec = importlib.util.spec_from_file_location(
        "logpai_drain", downloaded["logparser/Drain/Drain.py"]
    )
    drain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(drain)
    settings = read_settings(downloaded["logparser/Drain/benchmark.py"])
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summary = []
    for domain in DOMAINS:
        config = settings[domain]
        raw = downloaded[f"data/loghub_2k/{config['log_file']}"]
        reference = downloaded[f"data/loghub_2k/{config['log_file']}_structured.csv"]
        out = results / domain
        parser = drain.LogParser(
            config["log_format"], indir=str(raw.parent), outdir=str(out),
            depth=config["depth"], st=config["st"], rex=config["regex"],
        )
        start = perf_counter()
        parser.parse(raw.name)
        duration = perf_counter() - start
        rows = load_aligned(reference, out / f"{raw.name}_structured.csv")
        rows.to_csv(out / "aligned_predictions.csv", index=False)
        for scored_rows, scope in [(rows, "all_2000"), (rows.iloc[200:], "last_1800")]:
            scores = evaluate(scored_rows, domain, scope)
            scores["parse_seconds_all_2000"] = round(duration, 4)
            summary.append(scores)

    with (results / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
