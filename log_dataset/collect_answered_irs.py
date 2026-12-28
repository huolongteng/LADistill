"""Collect original Stack Overflow log questions paired with accepted answers."""
import html
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from build_core import OUTPUT, SOURCES, write_jsonl

TAGS = (
    "apache", "nginx", "tomcat", "apache-spark", "hadoop", "hdfs", "apache-kafka",
    "apache-flink", "hive", "hbase", "zookeeper", "cassandra", "elasticsearch",
    "logstash", "kubernetes", "docker", "mysql", "postgresql", "redis", "mongodb",
    "rabbitmq", "jenkins", "apache-camel", "wildfly",
)
RAW = SOURCES / "stackoverflow_accepted"
DEST = OUTPUT / "irs_answered"
BLOCK = re.compile(r"<pre\b[^>]*>(.*?)</pre>", re.I | re.S)
MARKER = re.compile(
    r"(?m)^.*(?:\b(?:ERROR|FATAL|WARN|CRITICAL)\b|\b[\w.$]+(?:Exception|Error):|"
    r"\d{4}[-/]\d{2}[-/]\d{2}[^\n]{0,90}\b(?:INFO|DEBUG|error|warn)\b)"
)
CAUSE = re.compile(r"\b(?:because|caused by|due to|reason|means that)\b", re.I)
ACTION = re.compile(r"\b(?:set|change|configure|install|upgrade|restart|remove|add|enable|disable|use|run)\b", re.I)
QUOTA = None


def plain(text):
    text = re.sub(r"<(?:br|/p|/div|/li)\s*/?>", "\n", text, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def fetch(endpoint, params, name):
    global QUOTA
    path = RAW / name
    if path.exists():
        return json.loads(path.read_text())
    if QUOTA is not None and QUOTA < 5:
        raise RuntimeError("Stack Exchange quota exhausted")
    url = "https://api.stackexchange.com/2.3/" + endpoint + "?" + urlencode(
        {"site": "stackoverflow", "filter": "withbody", **params})
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response:
                result = json.load(response)
            if "error_id" in result:
                raise RuntimeError(result.get("error_message", "API error"))
            path.write_text(json.dumps(result, ensure_ascii=False) + "\n")
            QUOTA = result.get("quota_remaining")
            if result.get("backoff"):
                time.sleep(min(result["backoff"], 60))
            return result
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    questions = {}
    errors = []
    for tag in TAGS:
        for page in range(1, 4):
            try:
                data = fetch("search/advanced", {
                    "tagged": tag, "accepted": "True", "body": "error",
                    "sort": "votes", "order": "desc", "pagesize": 100, "page": page,
                }, f"questions_{tag}_{page}.json")
            except (OSError, ValueError, RuntimeError) as error:
                errors.append({"tag": tag, "page": page, "error": str(error)[:150]})
                break
            for question in data.get("items", []):
                if question.get("accepted_answer_id"):
                    questions[question["question_id"]] = question
            if not data.get("has_more"):
                break
        print("Fetched", tag, "unique answered questions", len(questions), flush=True)
    eligible = {}
    for key, question in questions.items():
        blocks = [plain(block) for block in BLOCK.findall(question.get("body", ""))]
        logs = [block for block in blocks if MARKER.search(block)]
        if logs:
            eligible[key] = (question, logs)
    answers = {}
    ids = sorted({q["accepted_answer_id"] for q, _ in eligible.values()})
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        key = sha256(";".join(map(str, chunk)).encode()).hexdigest()[:16]
        try:
            data = fetch("answers/" + ";".join(map(str, chunk)), {"pagesize": 100},
                         f"answers_{key}.json")
        except (OSError, ValueError, RuntimeError) as error:
            errors.append({"answer_batch": start, "error": str(error)[:150]})
            continue
        answers.update({row["answer_id"]: row for row in data.get("items", [])})
    rows = []
    seen = set()
    for question, logs in eligible.values():
        answer = answers.get(question["accepted_answer_id"])
        if (not answer or not answer.get("is_accepted") or
                answer.get("question_id") != question["question_id"] or answer.get("score", -1) < 0):
            continue
        answer_text = plain(answer.get("body", ""))
        if len(answer_text) < 50:
            continue
        question_text = plain(question["body"])
        signature = " ".join((question_text + answer_text).casefold().split())
        if signature in seen:
            continue
        seen.add(signature)
        rows.append({
            "id": f'stackoverflow:{question["question_id"]}:{answer["answer_id"]}',
            "question_id": question["question_id"], "answer_id": answer["answer_id"],
            "title": html.unescape(question["title"]), "question": question_text,
            "logs": logs, "answer": answer_text,
            "question_url": question["link"], "answer_url": f'https://stackoverflow.com/a/{answer["answer_id"]}',
            "tags": question["tags"], "answer_score": answer["score"],
            "accepted": True, "question_owner": question.get("owner"),
            "answer_owner": answer.get("owner"),
            "question_license": question.get("content_license"),
            "answer_license": answer.get("content_license"),
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "source": "Stack Exchange API v2.3, original accepted answers",
            "task_status": "Original QA retained; I/R/S task assignment pending",
            "retrieval_hints": {"cause_wording": bool(CAUSE.search(answer_text)),
                                "action_wording": bool(ACTION.search(answer_text))},
        })
    write_jsonl(DEST / "stackoverflow_pairs.jsonl", rows)
    report = {
        "queried_tags": list(TAGS), "pages_per_tag": 3,
        "unique_questions_fetched": len(questions), "log_questions": len(eligible),
        "original_accepted_qa_pairs": len(rows), "task_status": "Not yet assigned to I/R/S",
        "tags": dict(Counter(tag for row in rows for tag in row["tags"])),
        "errors": errors,
    }
    (DEST / "counts.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tags"}), flush=True)


if __name__ == "__main__":
    main()
