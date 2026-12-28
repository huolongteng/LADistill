"""Verify released splits, matching anomaly labels against the raw sources."""
import csv
import hashlib
import io
import json
from collections import Counter
from zipfile import ZipFile

from build_core import (
    ADDITIONAL_TRAIN_PER_DOMAIN, BLOCK_ID, DOMAINS, INITIAL_EVAL_CAP, IRS_TASKS,
    LOGHUB, OUTPUT, SOURCES, TRAIN_PER_LABEL, VALIDATION_CAP, block_split, zip_member,
)
from prepare_irs import normalise, prepare_irs


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main():
    splits = {split: load(OUTPUT / f"{split}.jsonl") for split in ("train", "test")}
    assert not (OUTPUT / "validation.jsonl").exists()
    tasks = {split: Counter(row["task"] for row in rows) for split, rows in splits.items()}
    assert tasks["train"]["log_parsing"] == 1400
    assert set(tasks["train"]) == {"log_parsing", "anomaly_detection", *IRS_TASKS, "irs"}
    assert set(tasks["test"]) == {"log_parsing", "anomaly_detection", *IRS_TASKS, "irs"}
    assert tasks["test"]["log_parsing"] == 12600
    ids = [r["id"] for rows in splits.values() for r in rows]
    assert len(set(ids)) == len(ids)
    assert all(row["split"] == split and all(row[k].strip() for k in ("instruction", "input", "output"))
               for split, rows in splits.items() for row in rows)
    for domain in DOMAINS:
        for split, expected in [("train", 200), ("test", 1800)]:
            rows = [r for r in splits[split] if r["task"] == "log_parsing" and r["domain"] == domain]
            assert len(rows) == expected
            first = 1 if split == "train" else 201
            assert [r["source_line"] for r in rows] == list(range(first, first + expected))

    anomaly = [r for rows in splits.values() for r in rows if r["task"] == "anomaly_detection"]
    counts = Counter((r["domain"], r["split"], r["output"]) for r in anomaly)
    assert len({r["input"] for r in anomaly}) == len(anomaly)
    assert {r["domain"] for r in anomaly} == {"HDFS", "BGL"}
    for domain in ("HDFS", "BGL"):
        assert sum(counts[domain, "train", label] for label in ("normal", "abnormal")) == 6000
        assert sum(counts[domain, "test", label] for label in ("normal", "abnormal")) == 1500
    with ZipFile(SOURCES / "HDFS_v1.zip") as archive:
        with io.TextIOWrapper(zip_member(archive, "anomaly_label.csv"), encoding="utf-8-sig") as handle:
            hdfs_labels = {r["BlockId"]: {"Normal": "normal", "Anomaly": "abnormal"}[r["Label"]]
                           for r in csv.DictReader(handle)}
    hdfs_test_blocks = set()
    with (LOGHUB / "HDFS" / "HDFS_2k.log").open("rb") as handle:
        for number, line in enumerate(handle, start=1):
            if number > 200:
                hdfs_test_blocks.update(block.decode() for block in BLOCK_ID.findall(line))
    for row in (r for r in anomaly if r["domain"] == "HDFS"):
        block = row["sample_unit"]
        assert block not in hdfs_test_blocks
        assert hdfs_labels[block] == row["output"]
        assert all(set(BLOCK_ID.findall(line.encode())) == {block.encode()}
                   for line in row["input"].splitlines())

    bgl = {int(r["sample_unit"].split("-")[1]): r for r in anomaly if r["domain"] == "BGL"}
    with (LOGHUB / "BGL" / "BGL_2k.log").open("rb") as handle:
        bgl_test = {line.strip() for number, line in enumerate(handle, start=1) if number > 200}
    validated = 0
    with ZipFile(SOURCES / "BGL.zip") as archive, zip_member(archive, "BGL.log") as handle:
        window = []
        for number, raw in enumerate(handle, start=1):
            if (end := ((number - 1) // 20 + 1) * 20) not in bgl:
                continue
            assert raw.strip() not in bgl_test
            window.append(raw.split(maxsplit=1))
            if number == end:
                row = bgl[end]
                assert row["sample_unit"].startswith(f"{end - 19}-")
                assert len(window) == 20
                assert row["input"].splitlines() == [
                    line.decode("utf-8", errors="replace").rstrip("\r\n") for _, line in window
                ]
                assert row["output"] == ("abnormal" if any(tag != b"-" for tag, _ in window) else "normal")
                validated += 1
                window.clear()
    assert validated == len(bgl) == 7500
    train_ends = [end for end,row in bgl.items() if row["split"] == "train"]
    test_ends = [end for end,row in bgl.items() if row["split"] == "test"]
    assert max(train_ends) < min(test_ends)
    windows = sorted((end-19,end) for end in bgl)
    assert all(left[1] < right[0] for left,right in zip(windows,windows[1:]))

    effective_irs = {split: [row for row in rows if row["task"] in (*IRS_TASKS, "irs")]
                     for split,rows in splits.items()}
    assert {split: len(rows) for split,rows in effective_irs.items()} == {"train": 2117, "test": 907}
    original = {row["id"]: row for row in load(OUTPUT / "irs_answered" / "unified_irs.jsonl")}
    for split in ("train", "test"):
        original.update({row["id"]:row for row in load(OUTPUT / "irs_published" / f"{split}.jsonl")})
    log_split = {}
    for split,rows in effective_irs.items():
        prompts = [(row["task"],normalise(row["instruction"]),normalise(row["input"])) for row in rows]
        assert len(set(prompts)) == len(prompts)
        for row in rows:
            assert row["output"] == original[row["id"]]["output"]
            signatures = {normalise(row["input"])}
            signatures.update(normalise(log) for log in row.get("logs") or []
                              if len(normalise(log)) >= 80)
            for signature in signatures:
                assert log_split.setdefault(signature,split) == split

    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    assert manifest["status"] == "fixed"
    assert manifest["total"] == {split:len(rows) for split,rows in splits.items()}
    for path,checksum in manifest["files"].items():
        assert hashlib.sha256((OUTPUT / path).read_bytes()).hexdigest() == checksum
    print("Verified raw anomaly labels, sessions/windows, IRS source answers, split grouping and all frozen checksums.")
    print(json.dumps(manifest["total"]))


if __name__ == "__main__":
    main()
