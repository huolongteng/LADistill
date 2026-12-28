"""Build the supervised parsing and anomaly splits plus the published LogLM IRS seed."""
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"
OUTPUT = ROOT / "data"
LOGHUB = ROOT.parent / "drain_benchmark" / "upstream" / "data" / "loghub_2k"
DOMAINS = ("BGL", "Hadoop", "HDFS", "HPC", "Linux", "Proxifier", "Zookeeper")
BLOCK_ID = re.compile(rb"\bblk_-?\d+\b")
IRS_TASKS = ("log_interpretation", "root_cause_analysis", "solution_recommendation")
TRAIN_PER_LABEL = 1000
ADDITIONAL_TRAIN_PER_DOMAIN = 1000
INITIAL_EVAL_CAP = {"validation": 2000, "test": 4000}
VALIDATION_CAP = {"BGL": 6000, "HDFS": 8000}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    with partial.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


def parsing():
    splits = defaultdict(list)
    for domain in DOMAINS:
        source = LOGHUB / domain / f"{domain}_2k.log_structured.csv"
        with source.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(row["LineId"]) for row in rows] != list(range(1, 2001)):
            raise ValueError(f"Unexpected parsing rows for {domain}")
        for row in rows:
            n = int(row["LineId"])
            split = "train" if n <= 200 else "test"
            splits[split].append({
                "id": f"parsing:{domain}:{n}", "task": "log_parsing", "domain": domain,
                "instruction": "Convert the log into an event template by replacing variable parts with <*>.",
                "input": row["Content"], "output": row["EventTemplate"],
                "source": "LogPAI LogHub-2K", "source_line": n, "split": split,
            })
    return splits


def irs_seed():
    splits = defaultdict(list)
    published = json.loads((SOURCES / "LogLM" / "train.json").read_text())
    if len(published) != 2632 or not published[900]["instruction"].startswith("Classify"):
        raise ValueError("Unexpected LogLM training data layout")
    for task_index, task in enumerate(IRS_TASKS):
        train = published[task_index * 300:(task_index + 1) * 300]
        test = json.loads((SOURCES / "LogLM" / f"{task}_test.json").read_text())
        for split, samples in (("train", train), ("test", test)):
            for index, row in enumerate(samples, start=1):
                splits[split].append({
                    "id": f"loglm:{split}:{task}:{index}", "task": task,
                    "domain": "LogLM Apache-tagged cases", "source": "LogLM published IRS",
                    "source_row": index, "split": split, **row,
                })
    return splits


def zip_member(archive, filename):
    names = [name for name in archive.namelist() if name.rsplit("/", 1)[-1] == filename]
    if len(names) != 1:
        raise ValueError(f"Expected one {filename} in {archive.filename}")
    return archive.open(names[0])


def stable_key(value):
    return hashlib.blake2b(value, digest_size=8, person=b"ladistill-v1").digest()


def block_split(block):
    bucket = int.from_bytes(stable_key(block), "big") % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def anomaly_row(domain, unit, label, lines, split, provenance):
    return {
        "id": f"anomaly:{domain}:{unit}", "task": "anomaly_detection", "domain": domain,
        "instruction": "Classify the following log sequence as normal or abnormal. Return one label.",
        "input": "\n".join(lines), "output": label, "split": split,
        "source": "LogHub full release", "sample_unit": unit, "label_provenance": provenance,
    }


def hdfs():
    held_out = set()
    with (LOGHUB / "HDFS" / "HDFS_2k.log").open("rb") as handle:
        for i, line in enumerate(handle, start=1):
            if i > 200:
                held_out.update(BLOCK_ID.findall(line))
    with ZipFile(SOURCES / "HDFS_v1.zip") as archive:
        with io.TextIOWrapper(zip_member(archive, "anomaly_label.csv"), encoding="utf-8-sig") as handle:
            labels = {r["BlockId"].encode(): "abnormal" if r["Label"] == "Anomaly" else "normal"
                      for r in csv.DictReader(handle)}
        available = defaultdict(list)
        for block, label in labels.items():
            if block not in held_out:
                available[block_split(block), label].append(block)
        rng = random.Random(20261120)
        selected = {}
        for label in ("normal", "abnormal"):
            # Extra candidates allow deterministic replacement if a block has no eligible lines.
            for block in rng.sample(available["train", label], TRAIN_PER_LABEL + 300):
                selected[block] = "train"
        for split, cap in INITIAL_EVAL_CAP.items():
            pool = available[split, "normal"] + available[split, "abnormal"]
            for block in rng.sample(pool, cap + 800):
                selected[block] = split
        additional_pool = [block for label in ("normal", "abnormal")
                           for block in available["train", label] if block not in selected]
        extra = rng.sample(additional_pool, ADDITIONAL_TRAIN_PER_DOMAIN + 500)
        validation_pool = [block for label in ("normal", "abnormal")
                           for block in available["validation", label] if block not in selected]
        extra_validation = VALIDATION_CAP["HDFS"] - INITIAL_EVAL_CAP["validation"]
        for block in rng.sample(validation_pool, extra_validation):
            selected[block] = "validation"
        eval_cap = {**INITIAL_EVAL_CAP, "validation": VALIDATION_CAP["HDFS"]}

        contents = defaultdict(list)
        shared_blocks = set()
        requested = selected.keys() | set(extra)
        with zip_member(archive, "HDFS.log") as handle:
            for line in handle:
                ids = set(BLOCK_ID.findall(line))
                if len(ids) > 1:
                    shared_blocks.update(ids.intersection(requested))
                elif len(ids) == 1:
                    block = next(iter(ids))
                    if block in requested:
                        contents[block].append(line.decode("utf-8", errors="replace").rstrip("\r\n"))

        splits = defaultdict(list)
        counts = Counter()
        for block, split in selected.items():
            label = labels[block]
            if block in shared_blocks or not contents.get(block):
                continue
            if split == "train" and counts[split, label] >= TRAIN_PER_LABEL:
                continue
            if split != "train" and len(splits[split]) >= eval_cap[split]:
                continue
            splits[split].append(anomaly_row(
                "HDFS", block.decode(), label, contents[block], split, "HDFS_v1 anomaly_label.csv, block trace",
            ))
            counts[split, label] += 1
        for block in extra:
            if block in shared_blocks or not contents.get(block):
                continue
            splits["train"].append(anomaly_row(
                "HDFS", block.decode(), labels[block], contents[block], "train",
                "HDFS_v1 anomaly_label.csv, block trace",
            ))
            if len(splits["train"]) == 2 * TRAIN_PER_LABEL + ADDITIONAL_TRAIN_PER_DOMAIN:
                break
    return splits


def bgl():
    with (LOGHUB / "BGL" / "BGL_2k.log").open("rb") as handle:
        held_out = {line.strip() for i, line in enumerate(handle, start=1) if i > 200}
    splits = defaultdict(list)
    # Sample windows from a reproducible shuffled list of indices, then stream contents once.
    with ZipFile(SOURCES / "BGL.zip") as archive:
        window_size = 20
        pool = defaultdict(list)
        with zip_member(archive, "BGL.log") as handle:
            alert = False
            blocked = False
            count = 0
            for n, line in enumerate(handle, start=1):
                marker = line.split(maxsplit=1)[0]
                alert |= marker != b"-"
                blocked |= line.strip() in held_out
                count = n
                if n % window_size:
                    continue
                if not blocked:
                    pool["abnormal" if alert else "normal"].append(n)
                alert = blocked = False

        boundaries = (int(count * .8) // window_size * window_size,
                      int(count * .9) // window_size * window_size)
        rng = random.Random(20261120)
        selected = {}
        for label, ends in pool.items():
            for end in rng.sample([n for n in ends if n <= boundaries[0]], TRAIN_PER_LABEL):
                selected[end] = ("train", label)
        for split, cap in INITIAL_EVAL_CAP.items():
            lo, hi = ((boundaries[0], boundaries[1]) if split == "validation"
                      else (boundaries[1], count))
            pool_for_split = [(n, label) for label, ends in pool.items() for n in ends if lo < n <= hi]
            for end, label in rng.sample(pool_for_split, cap):
                selected[end] = (split, label)
        additional_pool = [(n, label) for label, ends in pool.items() for n in ends
                           if n <= boundaries[0] and n not in selected]
        for end, label in rng.sample(additional_pool, ADDITIONAL_TRAIN_PER_DOMAIN):
            selected[end] = ("train", label)
        validation_pool = [(n, label) for label, ends in pool.items() for n in ends
                           if boundaries[0] < n <= boundaries[1] and n not in selected]
        extra_validation = VALIDATION_CAP["BGL"] - INITIAL_EVAL_CAP["validation"]
        for end, label in rng.sample(validation_pool, extra_validation):
            selected[end] = ("validation", label)

        with zip_member(archive, "BGL.log") as handle:
            lines = []
            for n, line in enumerate(handle, start=1):
                end = (n + window_size - 1) // window_size * window_size
                if end not in selected:
                    continue
                parts = line.split(maxsplit=1)
                lines.append(parts[1].decode("utf-8", errors="replace").rstrip("\r\n"))
                if n == end:
                    split, label = selected[end]
                    unit = f"{end - window_size + 1}-{end}"
                    splits[split].append(anomaly_row(
                        "BGL", unit, label, lines, split,
                        "BGL first-column alert tags; abnormal if any of the 20 rows is tagged",
                    ))
                    lines = []
    return splits


def write_combined(data):
    for split in ("train", "validation", "test"):
        combined = [row for group in data.values() for row in group.get(split, [])]
        if len({row["id"] for row in combined}) != len(combined):
            raise ValueError(f"Duplicate sample identifiers in {split}")
        write_jsonl(OUTPUT / f"{split}.jsonl", combined)
    counts = {group: {split: dict(Counter(f'{x["task"]}|{x["domain"]}|{x["output"]}'
                                         if x["task"] == "anomaly_detection" else
                                         f'{x["task"]}|{x["domain"]}' for x in rows))
                     for split, rows in splits.items()} for group, splits in data.items()}
    (OUTPUT / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")


def main():
    from prepare_irs import write_irs

    data = {"parsing": parsing()}
    published = irs_seed()
    for split, rows in published.items():
        write_jsonl(OUTPUT / "irs_published" / f"{split}.jsonl", rows)
    for task, splits in data.items():
        for split, rows in splits.items():
            write_jsonl(OUTPUT / task / f"{split}.jsonl", rows)
    print("Parsing and published IRS seed written.", flush=True)

    anomaly = defaultdict(list)
    for build in (bgl, hdfs):
        splits = build()
        for split, rows in splits.items():
            anomaly[split].extend(rows)
        print(build.__name__, {split: len(rows) for split, rows in splits.items()}, flush=True)
    validation = []
    for domain in ("BGL", "HDFS"):
        for label, cap in (("normal", 400), ("abnormal", 100)):
            pool = [row for row in anomaly["validation"]
                    if row["domain"] == domain and row["output"] == label]
            validation.extend(random.Random(f"validation-v2:{domain}:{label}").sample(pool, cap))
    anomaly["validation"] = validation
    for split, rows in anomaly.items():
        write_jsonl(OUTPUT / "anomaly" / f"{split}.jsonl", rows)
    for domain in ("BGL", "HDFS"):
        counts = Counter(row["output"] for row in anomaly["train"] if row["domain"] == domain)
        if (sum(counts.values()) != 2 * TRAIN_PER_LABEL + ADDITIONAL_TRAIN_PER_DOMAIN
                or min(counts.values()) < TRAIN_PER_LABEL):
            raise ValueError(f"Unexpected {domain} train split: {counts}")
    data["anomaly"] = anomaly
    data["irs"] = write_irs()
    write_combined(data)
    from freeze_dataset import main as freeze
    freeze()


if __name__ == "__main__":
    main()
