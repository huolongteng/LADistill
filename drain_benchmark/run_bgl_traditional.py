"""Evaluate traditional LogPAI parsers on the frozen BGL 200/1,800 split."""
import argparse
import importlib
import importlib.util
import random
import re
import sys
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from run import ROOT, read_settings, template_pattern
from run_bgl_10_90 import score


PARSERS = ("Spell", "IPLoM", "LogSig", "LKE", "MoLFI")
SETTINGS = {"Spell": ("tau",), "IPLoM": ("CT", "lowerBound"),
            "LogSig": ("groupNum",), "LKE": ("split_threshold",), "MoLFI": ()}
ASSIGNMENT = {"Spell": "native read-only match", "MoLFI": "native read-only match",
              "IPLoM": "fixed template full match", "LogSig": "fixed template full match",
              "LKE": "fixed template full match"}


def load_parser(name):
    sources = ROOT / "upstream" / "logparser"
    if name == "MoLFI":
        sys.path.insert(0, str(sources.parent))
        return importlib.import_module("logparser.MoLFI.src.MoLFI")
    spec = importlib.util.spec_from_file_location(f"logpai_{name}", sources / name / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def render_pattern(template, spelling):
    if spelling == "Spell":
        separator = r"[\s=:,]+"
        parts = ["(.+?)" if token == "<*>" else re.escape(token) for token in template.split()]
        return re.compile(r"[\s=:,]*" + separator.join(parts) + r"[\s=:,]*")
    parts = re.split(r"(<\*>|\s+)", template)
    pattern = []
    punctuation = "<>=:,;'(){}[]"
    for i, part in enumerate(parts):
        if part == "<*>":
            pattern.append("(.+?)")
        elif part.isspace():
            neighbors = parts[i - 1], parts[i + 1]
            pattern.append(r"\s*" if any(x and x in punctuation for x in neighbors) else r"\s+")
        else:
            pattern.append(re.escape(part))
    return re.compile("".join(pattern))


def render_template(content, template, spelling):
    matched = render_pattern(template, spelling).fullmatch(content)
    if matched is None:
        return template
    rendered = content
    for i in range(len(matched.groups()), 0, -1):
        start, end = matched.span(i)
        rendered = rendered[:start] + "<*>" + rendered[end:]
    return rendered


def spell_predict(module, parser, raw_train, test):
    parser.logname = raw_train.name
    parser.load_data()
    tree = module.Node()
    clusters = []

    def get_cluster(content):
        tokens = [x for x in re.split(r"[\s=:,]", parser.preprocess(content)) if x]
        literals = [x for x in tokens if x != "<*>"]
        cluster = parser.PrefixTreeMatch(tree, literals, 0)
        if cluster is None:
            cluster = parser.SimpleLoopMatch(clusters, literals)
        lcs_match = cluster is None
        if lcs_match:
            cluster = parser.LCSMatch(clusters, tokens)
        return tokens, cluster, lcs_match

    for row in parser.df_log.itertuples(index=False):
        tokens, cluster, lcs_match = get_cluster(row.Content)
        if cluster is None:
            cluster = module.LCSObject(logTemplate=tokens, logIDL=[row.LineId])
            clusters.append(cluster)
            parser.addSeqToPrefixTree(tree, cluster)
        elif lcs_match:
            revised = parser.getTemplate(parser.LCS(tokens, cluster.logTemplate), cluster.logTemplate)
            if revised != cluster.logTemplate:
                parser.removeSeqFromPrefixTree(tree, cluster)
                cluster.logTemplate = revised
                parser.addSeqToPrefixTree(tree, cluster)

    ids = {cluster: f"S{i}" for i, cluster in enumerate(clusters, start=1)}
    training_templates = pd.DataFrame(
        [(ids[c], " ".join(c.logTemplate)) for c in clusters],
        columns=["EventId", "EventTemplate"],
    )
    output = []
    for row in test.itertuples(index=False):
        _, cluster, _ = get_cluster(row.content)
        if cluster is None:
            output.append((f"unmatched_{row.LineId}", ""))
        else:
            template = render_template(row.content, " ".join(cluster.logTemplate), "Spell")
            output.append((ids[cluster], template))
    return training_templates, output


def batch_predict(parser, name, raw_train, output_dir, test):
    parser.parse(raw_train.name)
    templates = pd.read_csv(
        output_dir / f"{raw_train.name}_templates.csv", dtype=str, keep_default_na=False
    )
    predictions = []
    if name == "MoLFI":
        indices = {row.EventTemplate: row.EventId for row in templates.itertuples(index=False)}
        for row in test.itertuples(index=False):
            matched = parser.match_df(row.content)
            if matched is None:
                predictions.append((f"unmatched_{row.LineId}", ""))
            else:
                normalized = " ".join("<*>" if token in {"*", "#spec#"} else token
                                      for token in matched.split())
                predictions.append((indices[matched], render_template(row.content, normalized, name)))
        return templates, predictions

    candidates = [r for r in templates.itertuples(index=False) if r.EventTemplate.strip()]
    candidates.sort(key=lambda r: (
        -len(r.EventTemplate.replace("<*>", "").split()),
        -int(r.Occurrences),
        r.EventId,
    ))
    patterns = [(row.EventId, row.EventTemplate, template_pattern(row.EventTemplate))
                for row in candidates]
    for row in test.itertuples(index=False):
        match = next(((event_id, template) for event_id, template, pattern in patterns
                      if pattern.fullmatch(row.content)), None)
        predictions.append(match if match is not None else (f"unmatched_{row.LineId}", ""))
    return templates, predictions


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("parsers", nargs="*", metavar="PARSER")
    methods = args.parse_args().parsers or PARSERS
    unknown = set(methods) - set(PARSERS)
    if unknown:
        args.error(f"Unknown parsers: {', '.join(sorted(unknown))}")
    output = ROOT / "results" / "BGL_10_90" / "traditional"
    output.mkdir(parents=True, exist_ok=True)
    src = ROOT / "upstream" / "data" / "loghub_2k" / "BGL" / "BGL_2k.log"
    head = output / "BGL_train_200.log"
    raw_lines = src.read_bytes().splitlines(keepends=True)
    if len(raw_lines) != 2000:
        raise ValueError("Expected 2,000 raw BGL lines")
    head.write_bytes(b"".join(raw_lines[:200]))
    frozen = pd.read_csv(output.parent / "frozen.csv", keep_default_na=False)
    test = frozen[["LineId", "Time", "content", "ref_event_id", "ref_template"]]
    if test.LineId.tolist() != list(range(201, 2001)):
        raise ValueError("Test rows must be exactly the chronological BGL tail")

    log_format_regex = load_parser("Drain").LogParser.generate_logformat_regex
    for name in methods:
        random.seed(0)
        np.random.seed(0)
        config = read_settings(ROOT / "upstream" / "logparser" / name / "benchmark.py")["BGL"]
        module = load_parser(name)
        parser_dir = output / name
        parser_dir.mkdir(exist_ok=True)
        settings = {key: config[key] for key in SETTINGS[name]}
        if name == "LKE":
            settings["outdir"] = str(parser_dir) + "/"
        else:
            settings["outdir"] = str(parser_dir)
        # The shared LogPAI header parser uses a regex replacement compatible with new regex.
        if name == "MoLFI":
            module.logloader.LogLoader._generate_logformat_regex = log_format_regex
        else:
            module.LogParser.generate_logformat_regex = log_format_regex
        parser = module.LogParser(log_format=config["log_format"], rex=config["regex"],
                                  indir=str(output), **settings)
        start = perf_counter()
        if name == "Spell":
            templates, predictions = spell_predict(module, parser, head, test)
        else:
            templates, predictions = batch_predict(parser, name, head, parser_dir, test)
        rows = test.copy()
        rows[["pred_event_id", "pred_template"]] = pd.DataFrame(predictions)
        result = score(rows, "frozen")
        result.update(method=name, assignment=ASSIGNMENT[name], warmup_lines=200,
                      learned_templates=len(templates), runtime_seconds=round(perf_counter()-start, 5))
        templates.to_csv(parser_dir / "training_templates.csv", index=False)
        rows.to_csv(parser_dir / "aligned_predictions.csv", index=False)
        pd.DataFrame([result]).to_csv(parser_dir / "summary.csv", index=False)
        print(name, result, flush=True)
    results = [pd.read_csv(output / name / "summary.csv") for name in (*PARSERS, "FT-tree")
               if (output / name / "summary.csv").is_file()]
    pd.concat(results, ignore_index=True).to_csv(output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
