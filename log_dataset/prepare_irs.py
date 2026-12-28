"""Keep the published IRS test split and filter duplicate training prompts."""
import json
import re
import hashlib
from collections import Counter, defaultdict

from build_core import OUTPUT, write_jsonl


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def normalise(text):
    fenced = re.fullmatch(r"```[^\n]*\n(.*?)\n```", text.strip(), flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    return " ".join(text.casefold().split())


def prepare_irs():
    published = OUTPUT / "irs_published"
    train = load_jsonl(published / "train.jsonl")
    test = load_jsonl(published / "test.jsonl")
    held_out = defaultdict(list)
    for row in test:
        held_out[normalise(row["input"])].append(row["id"])

    kept = []
    removed = []
    prompts = {}
    for row in train:
        query = normalise(row["input"])
        prompt = (row["task"], normalise(row["instruction"]), query)
        if query in held_out:
            removed.append({"id": row["id"], "task": row["task"], "reason": "test_input",
                            "matching_ids": held_out[query]})
        elif prompt in prompts:
            removed.append({"id": row["id"], "task": row["task"], "reason": "train_prompt",
                            "matching_ids": [prompts[prompt]]})
        else:
            kept.append(row)
            prompts[prompt] = row["id"]
    # Group original cases by their full normalized log, keeping their task-specific answers.
    additions = load_jsonl(OUTPUT / "irs_answered" / "unified_irs.jsonl")
    old_inputs = {normalise(row["input"]) for row in train + test}
    old_answers = {normalise(row["output"]) for row in train + test}
    seen_questions = set()
    new_cases = []
    for row in additions:
        query = normalise(row["input"])
        logs = {normalise(log) for log in row.get("logs") or [] if len(normalise(log)) >= 80}
        if query in old_inputs or logs & old_inputs or normalise(row["output"]) in old_answers:
            removed.append({"id": row["id"], "reason": "published_case_overlap"})
            continue
        if query in seen_questions:
            removed.append({"id": row["id"], "reason": "duplicate_new_question"})
            continue
        seen_questions.add(query)
        new_cases.append(row)

    # Shared substantial log excerpts bind source cases into a single split.
    parents = list(range(len(new_cases)))
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    keys = {}
    for index, row in enumerate(new_cases):
        signatures = {normalise(row["input"])}
        signatures.update(normalise(log) for log in row.get("logs") or []
                          if len(normalise(log)) >= 80)
        for signature in signatures:
            if signature in keys:
                parents[root(index)] = root(keys[signature])
            keys[signature] = index
    groups = defaultdict(list)
    for index, row in enumerate(new_cases):
        groups[root(index)].append(row)
    splits = {"train": kept, "validation": [], "test": test}
    for group in groups.values():
        group_key = min(row["id"] for row in group)
        bucket = int.from_bytes(hashlib.sha256(group_key.encode()).digest()[:8], "big") % 10
        split = "validation" if bucket == 0 else "train"
        for row in group:
            splits[split].append({**row, "split": split,
                "domain": "Stack Overflow" if row["id"].startswith("stackoverflow:") else "Microsoft Q&A"})
    # Hold out every original task of a case also used by a new held-out case.
    heldout_inputs = {normalise(row["input"]) for row in splits["validation"] + splits["test"]}
    assert not any(normalise(row["input"]) in heldout_inputs for row in splits["train"])
    return splits, removed


def write_irs():
    splits, removed = prepare_irs()
    for split, rows in splits.items():
        write_jsonl(OUTPUT / "irs" / f"{split}.jsonl", rows)
    write_jsonl(OUTPUT / "irs" / "dedup_removed.jsonl", removed)
    return splits


if __name__ == "__main__":
    from build_core import write_combined

    splits = write_irs()
    write_combined({
        **{group: {path.stem: load_jsonl(path) for path in (OUTPUT / group).glob("*.jsonl")}
           for group in ("parsing", "anomaly")},
        "irs": splits,
    })
    from freeze_dataset import main as freeze
    freeze()
