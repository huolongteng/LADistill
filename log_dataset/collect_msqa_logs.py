"""Select log-bearing original accepted QAs from the Microsoft MSQA release."""
import csv
import json
from collections import Counter
from hashlib import sha256

from build_core import OUTPUT, SOURCES, write_jsonl
from collect_answered_irs import MARKER, CAUSE, ACTION

def main():
    csv.field_size_limit(10_000_000)
    source = SOURCES / "MSQA" / "msqa-32k.csv"
    selected = []
    seen = set()
    total = 0
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            total += 1
            question, answer = row["QuestionText"].strip(), row["AnswerText"].strip()
            if not MARKER.search(question) or len(answer) < 50:
                continue
            signature = sha256(" ".join((question + answer).casefold().split()).encode()).hexdigest()
            if signature in seen:
                continue
            seen.add(signature)
            selected.append({
                "id": f'msqa:{row["QuestionId"]}:{row["AnswerId"]}',
                "question_id": row["QuestionId"], "answer_id": row["AnswerId"],
                "question": question, "answer": answer,
                "question_url": row["Url"], "tags": row["Tags"],
                "source": "Microsoft MSQA official release, original accepted human answer",
                "source_url": "https://github.com/microsoft/Microsoft-Q-A-MSQA-",
                "source_split": row["Split"], "answer_score": row["AnswerScore"],
                "task_status": "Log/error-text candidate; I/R/S assignment pending",
                "retrieval_hints": {"cause_wording": bool(CAUSE.search(answer)),
                                    "action_wording": bool(ACTION.search(answer))},
            })
    directory = OUTPUT / "irs_answered"
    write_jsonl(directory / "msqa_pairs.jsonl", selected)
    report = {"original_rows": total, "log_error_question_answer_candidates": len(selected),
              "original_splits": dict(Counter(row["source_split"] for row in selected)),
              "note": "Regex selection can retain prose containing error messages. Original answers preserved; task suitability requires screening."}
    (directory / "msqa_counts.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)

if __name__ == "__main__":
    main()
