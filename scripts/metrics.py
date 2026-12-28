"""Pure metrics extracted unchanged from our original evaluation code."""
import math
import re
from collections import Counter
from functools import lru_cache

@lru_cache(maxsize=50000)
def variable_indices(content, template):
    parts = re.split('(<\\*>|\\s+)', template.strip())
    pattern = ''.join(('(.*?)' if part == '<*>' else '\\s+' if part.isspace() else re.escape(part) for part in parts))
    match = re.fullmatch(pattern, content)
    if match is None:
        return None
    spans = [match.span(i) for i in range(1, len(match.groups()) + 1)]
    return {i for i, word in enumerate(re.finditer('\\S+', content)) if any((word.start() < end and start < word.end() for start, end in spans))}

def parsing_metrics(rows):
    true = Counter((row['reference'] for row in rows))
    pred = Counter((row['prediction'] for row in rows))
    joint = Counter(((row['reference'], row['prediction']) for row in rows))
    combinations = lambda counts: sum((math.comb(count, 2) for count in counts.values()))
    a, b, tp = (combinations(true), combinations(pred), combinations(joint))
    all_pairs = math.comb(len(rows), 2)
    token_tp = token_fp = token_fn = aligned = 0
    for row in rows:
        reference = variable_indices(row['input'], row['reference'])
        prediction = variable_indices(row['input'], row['prediction'])
        if reference is not None and prediction is not None:
            aligned += 1
            token_tp += len(reference & prediction)
            token_fp += len(prediction - reference)
            token_fn += len(reference - prediction)
    denominator = 2 * token_tp + token_fp + token_fn
    return {'n': len(rows), 'ri': 1 - (a + b - 2 * tp) / all_pairs if all_pairs else 1, 'pair_f1': 2 * tp / (a + b) if a + b else 1, 'template_exact': sum((row['reference'] == row['prediction'] for row in rows)) / len(rows), 'variable_token_f1_on_aligned': 2 * token_tp / denominator if denominator else None, 'token_alignment_coverage': aligned / len(rows)}

def anomaly_metrics(rows):
    counts = Counter()
    for row in rows:
        label = row['prediction'].strip().lower().rstrip('.')
        true = row['reference']
        counts['invalid'] += label not in ('normal', 'abnormal')
        counts['correct'] += label == true
        counts['tp'] += label == 'abnormal' and true == 'abnormal'
        counts['fp'] += label == 'abnormal' and true == 'normal'
        counts['fn'] += label != 'abnormal' and true == 'abnormal'
        counts['tn'] += label == 'normal' and true == 'normal'
    tp, fp, fn = (counts['tp'], counts['fp'], counts['fn'])
    return {'n': len(rows), **dict(counts), 'accuracy': counts['correct'] / len(rows), 'precision': tp / (tp + fp) if tp + fp else 0, 'recall': tp / (tp + fn) if tp + fn else 0, 'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0}
