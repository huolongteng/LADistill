"""Keep one IRS case with its complete original community answer."""
import json
from collections import Counter

from build_core import OUTPUT, write_jsonl
from prepare_irs import load_jsonl, normalise
from screen_answered_irs import CACHE, DIRECTORY, MODEL, paragraphs

def main():
    originals = load_jsonl(DIRECTORY / "stackoverflow_pairs.jsonl") + load_jsonl(DIRECTORY / "msqa_pairs.jsonl")
    original_by_id = {row["id"]: row for row in originals}
    reviewed = {}
    for file in sorted(CACHE.glob("batch_*.json")):
        data = json.loads(file.read_text())
        for key in data["case_ids"]:
            value = data["decisions"].get(key, {})
            count = len(paragraphs(original_by_id[key]["answer"]))
            reviewed[key] = isinstance(value, dict) and any(
                isinstance(indices, list) and indices
                and all(type(index) is int and 0 <= index < count for index in indices)
                for letter, indices in value.items()
                if letter in ("I", "R", "S"))
    selected, seen, removed = [], set(), []
    for source in originals:
        key = source["id"]
        if not reviewed.get(key):
            continue
        signature = normalise(source["question"])
        if signature in seen:
            removed.append({"id": key, "reason": "duplicate_question"})
            continue
        seen.add(signature)
        title = source.get("title", "").strip()
        question = source["question"]
        model_input = title + "\n\n" + question if title else question
        selected.append({
            "id": key, "task": "irs",
            "instruction": "Analyze the reported log problem and provide an explanation, diagnosis or solution supported by this case.",
            "input": model_input, "output": source["answer"],
            "logs": source.get("logs"),
            "source": source["source"], "source_url": source["question_url"],
            "source_split": source.get("source_split"),
            "answer_url": source.get("answer_url"), "question_id": source["question_id"],
            "answer_id": source["answer_id"], "tags": source["tags"],
            "question_owner": source.get("question_owner"), "answer_owner": source.get("answer_owner"),
            "question_license": source.get("question_license"), "answer_license": source.get("answer_license"),
            "answer_score": source["answer_score"], "selection_model": MODEL,
            "label_provenance": "Complete original accepted answer; automatic relevance screening",
        })
    write_jsonl(DIRECTORY / "unified_irs.jsonl", selected)
    write_jsonl(DIRECTORY / "unified_duplicates.jsonl", removed)
    summary = {
        "collected_original_pairs": len(originals),
        "screened_pairs": len(reviewed),
        "selected_unified_cases": len(selected),
        "by_source": dict(Counter("stackoverflow" if x["id"].startswith("stackoverflow:") else "msqa" for x in selected)),
        "source_splits": dict(Counter(x["source_split"] or "unspecified" for x in selected)),
        "format": "One source case, one full original answer; IRS kept as one task",
        "split_assignment": "Pending; original MSQA split metadata retained",
    }
    (DIRECTORY / "unified_counts.json").write_text(json.dumps(summary,indent=2)+"\n")
    reference = {row["id"]: row for row in originals}
    assert len({row["id"] for row in selected}) == len(selected)
    assert all(row["output"] == reference[row["id"]]["answer"] for row in selected)
    print(summary)

if __name__=="__main__":
    main()
