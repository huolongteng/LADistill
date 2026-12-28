"""Score supplied predictions; no model loading, inference or API calls."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from rouge_score import rouge_scorer
    import sacrebleu
    from metrics import parsing_metrics, anomaly_metrics
    groups = defaultdict(list)
    ids = set()
    for line in args.predictions.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ('id', 'task', 'domain', 'input', 'reference', 'prediction'):
            if key not in row:
                raise ValueError(f'Missing field: {key}')
        if row['id'] in ids:
            raise ValueError(f"Duplicate id: {row['id']}")
        ids.add(row['id'])
        groups[(row['task'], row['domain'])].append(row)
    if not ids:
        raise ValueError('No predictions supplied')
    results = {'log_parsing': {}, 'anomaly_detection': {}, 'irs': {}}
    irs = defaultdict(list)
    for (task, domain), rows in sorted(groups.items()):
        if task in ('log_parsing', 'anomaly_detection'):
            metric = parsing_metrics if task == 'log_parsing' else anomaly_metrics
            results[task][domain] = metric(rows)
        else:
            irs[task].extend(rows)
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    for task, rows in sorted(irs.items()):
        scores = [scorer.score(row['reference'], row['prediction']) for row in rows]
        results['irs'][task] = {'n': len(rows), 'bleu': sacrebleu.corpus_bleu(
            [row['prediction'] for row in rows], [[row['reference'] for row in rows]]).score,
            **{key: sum(score[key].fmeasure for score in scores) / len(rows)
               for key in ('rouge1', 'rouge2', 'rougeL')}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
