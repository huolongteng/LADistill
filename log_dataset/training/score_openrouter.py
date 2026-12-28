"""Score saved raw API outputs under the existing comparison protocol."""
import sys,json
from pathlib import Path
from collections import Counter
import evaluate

evaluate.variable_indices=lambda *args:None
out=Path(sys.argv[1]);rows=[json.loads(s) for s in (out/'predictions.jsonl').open()]
assert len(rows)==len({r['id'] for r in rows})
metrics=evaluate.summarize(rows)
for result in metrics['log_parsing'].values():
 result.pop('variable_token_f1_on_aligned',None);result.pop('token_alignment_coverage',None)
metrics['log_parsing_macro']={k:sum(v[k] for v in metrics['log_parsing'].values())/len(metrics['log_parsing']) for k in ['ri','pair_f1','template_exact']}
usage=Counter()
for row in rows:
 u=row['response'].get('usage',{})
 for k in ['prompt_tokens','completion_tokens','cost']:usage[k]+=u.get(k,0) or 0
metrics['usage']=dict(usage);metrics['configuration']=json.loads((out/'configuration.json').read_text())
metrics['coverage']={'completed':len(rows),'expected':16507,'complete':len(rows)==16507}
(out/'comparison_metrics.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
