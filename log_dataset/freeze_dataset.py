"""Finalize deterministic train/test splits and record reproducible dataset checksums."""
import hashlib
import json
from collections import Counter, defaultdict

from build_core import OUTPUT, write_combined, write_jsonl
from prepare_irs import load_jsonl, normalise

SEED = 20261120


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def partition_irs(rows):
    parents = list(range(len(rows)))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    keys = {}
    for index, row in enumerate(rows):
        signatures = {"input:" + normalise(row["input"])}
        signatures.update("input:" + normalise(log) for log in row.get("logs") or []
                          if len(normalise(log)) >= 80)
        for signature in signatures:
            if signature in keys:
                parents[root(index)] = root(keys[signature])
            keys[signature] = index
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[root(index)].append(row)
    groups = sorted(groups.values(), key=lambda group: digest(min(r["id"] for r in group)))
    # Exact target counts while preserving every case group.
    target = round(len(rows) * .3)
    reachable = {0: ()}
    for index, group in enumerate(groups):
        size = len(group)
        for count, chosen in sorted(list(reachable.items()), reverse=True):
            if count + size <= target and count + size not in reachable:
                reachable[count + size] = chosen + (index,)
        if target in reachable:
            break
    if target not in reachable:
        raise ValueError("Exact IRS ratio cannot preserve case groups")
    testing = set(reachable[target])
    splits = defaultdict(list)
    for index, group in enumerate(groups):
        split = "test" if index in testing else "train"
        splits[split].extend({**row, "split": split} for row in group)
    return splits


def main():
    anomaly = []
    irs = []
    for split in ("train", "validation", "test"):
        for group, target in (("anomaly", anomaly), ("irs", irs)):
            path = OUTPUT / group / f"{split}.jsonl"
            if path.exists():
                target.extend(load_jsonl(path))
    anomaly.sort(key=lambda row: row["id"])
    irs.sort(key=lambda row: row["id"])
    if len(anomaly) != 15000 or len(irs) != 3024:
        raise ValueError(f"Unexpected source pool sizes: {len(anomaly)}, {len(irs)}")
    for rows in (anomaly, irs):
        assert len(rows) == len({row["id"] for row in rows})
        prompts = {(row["task"], normalise(row["instruction"]), normalise(row["input"])) for row in rows}
        assert len(rows) == len(prompts)

    ad = defaultdict(list)
    bgl = sorted((row for row in anomaly if row["domain"] == "BGL"),
                 key=lambda row: int(row["sample_unit"].split("-")[0]))
    for index, row in enumerate(bgl):
        split = "train" if index < 6000 else "test"
        ad[split].append({**row, "split": split})
    # HDFS sessions are independent grouping units, stratified by the original label.
    for label in ("normal", "abnormal"):
        pool = sorted((row for row in anomaly if row["domain"] == "HDFS" and row["output"] == label),
                      key=lambda row: digest(f'{SEED}:{row["id"]}'))
        boundary = round(len(pool) * .8)
        for index, row in enumerate(pool):
            split = "train" if index < boundary else "test"
            ad[split].append({**row, "split": split})
    assert len(ad["train"]) == 12000 and len(ad["test"]) == 3000
    data = {
        "parsing": {split: load_jsonl(OUTPUT / "parsing" / f"{split}.jsonl") for split in ("train", "test")},
        "anomaly": ad, "irs": partition_irs(irs),
    }
    for group in ("anomaly", "irs"):
        for split, rows in data[group].items():
            rows.sort(key=lambda row: row["id"])
            write_jsonl(OUTPUT / group / f"{split}.jsonl", rows)
        (OUTPUT / group / "validation.jsonl").unlink(missing_ok=True)
    write_combined(data)
    (OUTPUT / "validation.jsonl").unlink(missing_ok=True)
    audit = {}
    for group, splits in data.items():
        signatures = {split: {digest(normalise(row["input"])) for row in rows}
                      for split, rows in splits.items()}
        overlaps = signatures["train"] & signatures["test"]
        audit[group] = {
            "counts": {split: len(rows) for split, rows in splits.items()},
            "normalised_input_overlap": len(overlaps),
            "duplicate_inputs_within_split": {
                split: len(rows) - len(signatures[split]) for split, rows in splits.items()
            },
        }
        if group != "parsing":
            assert not overlaps
    assert all(row["output"] == next_row["output"]
               for row,next_row in zip(sorted(irs,key=lambda r:r["id"]),
                                        sorted(data["irs"]["train"]+data["irs"]["test"],key=lambda r:r["id"])))
    audit["parsing"]["note"] = "Original LogLM splits retained, including repeated source log messages."
    audit["irs"]["note"] = "Different instructions on the same log remain separate QA records, grouped into one split."
    audit["anomaly"]["labels"] = {
        split: dict(Counter(f'{row["domain"]}|{row["output"]}' for row in rows))
        for split,rows in ad.items()
    }
    paths = [OUTPUT / f"{split}.jsonl" for split in ("train", "test")]
    paths += [OUTPUT / group / f"{split}.jsonl"
              for group in data for split in ("train", "test")]
    manifest = {
        "status": "fixed", "seed": SEED, "tasks": audit,
        "split_rules": {
            "parsing": "LogLM original 1400/12600 split preserved.",
            "anomaly": "80/20 on the existing 15000-sample pool. BGL chronological by original line position; HDFS label-stratified deterministic hash of BlockId.",
            "irs": "70/30 on merged deduplicated QA records. Identical normalized inputs and shared substantial log excerpts grouped before assignment. Source train/test flags ignored.",
        },
        "files": {str(path.relative_to(OUTPUT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        "total": {split: sum(len(splits[split]) for splits in data.values()) for split in ("train", "test")},
        "dedup_scope": "Exact IDs, task/instruction/input prompts, normalized full-input overlap and grouped IRS log excerpts. Semantic paraphrase deduplication has not been performed.",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
