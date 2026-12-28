"""Collect complete multi-task model evaluations for RQ1."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sources={
 'Gemma3-4B teacher':root/'gemma3_h100_teacher/results/evaluation/metrics.json',
 'LADistill Gemma3-270M alpha=0.3':root/'gemma3_okd_alpha_03/evaluations/student_kd/metrics.json',
 'qwen/qwen3-14b':root/'evaluations/openrouter_qwen3-14b/comparison_metrics.json',
 'tencent/hy4-flash':root/'evaluations/openrouter_tencent_hy4-flash/comparison_metrics.json',
 'meta-llama/llama-3.3-70b-instruct':root/'evaluations/openrouter_llama-3.3-70b-instruct/comparison_metrics.json',
 'openai/gpt-6.2-sol':root/'evaluations/openrouter_gpt-6.2-sol/comparison_metrics.json',
}
result={}
for name,p in sources.items():
 if not p.exists():continue
 d=json.loads(p.read_text())
 if 'coverage' in d and not d['coverage']['complete']:continue
 parsing=list(d['log_parsing'].values())
 result[name]={'source':str(p.relative_to(root)), 'parsing_RI':sum(x['ri'] for x in parsing)/len(parsing), 'parsing_F1':sum(x['pair_f1'] for x in parsing)/len(parsing), 'anomaly_F1':d['anomaly_detection']['overall']['f1'], 'IRS_ROUGE_L':d['irs']['rougeL'], 'IRS_BLEU':d['irs']['bleu'], 'details':d}
(root/'rq1_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
