"""Rerun only AD; preserve previous complete results and refresh RQ1."""
import os,sys,json,subprocess,shutil,time
from pathlib import Path
r=Path(__file__).resolve().parents[1];out=r/'evaluations/openrouter_llama-3.3-70b-instruct'
backup=out/'before_ad_rerun'
backup.mkdir(exist_ok=True)
for name in ['predictions.jsonl','configuration.json','comparison_metrics.json','status.json','pipeline_status.json']:
 if not (backup/name).exists():shutil.copy2(out/name,backup/name)
# On first launch retain all non-AD records; subsequent launches resume new AD records.
marker=out/'ad_rerun_initialized.json'
if not marker.exists():
 rows=[json.loads(l) for l in (backup/'predictions.jsonl').open()]
 (out/'predictions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows if x['task']!='anomaly_detection'))
 (out/'configuration.json').unlink(missing_ok=True)
 (out/'comparison_metrics.json').unlink(missing_ok=True)
 marker.write_text(json.dumps({'started':time.time(),'scope':'3000 AD only','original_results':'before_ad_rerun','other_tasks':'unchanged original requests'}))
os.environ['OPENROUTER_LIMIT_OVERRIDES']='{"anomaly_detection":256}'
os.environ['OPENROUTER_AD_SUFFIX']=' Output exactly one lowercase word: normal or abnormal. Do not include explanations, punctuation, or any other text.'
subprocess.run([sys.executable,'-u',str(r/'training/openrouter_pipeline.py')],check=True)
