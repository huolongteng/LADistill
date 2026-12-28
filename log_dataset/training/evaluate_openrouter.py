"""Resumable fixed-test evaluation through OpenRouter; preserves raw responses."""
import concurrent.futures as cf
import hashlib,json,os,time,threading
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
ROOT=Path(__file__).resolve().parents[1]
MODEL=os.environ.get('OPENROUTER_MODEL','qwen/qwen3-14b')
OUT=Path(os.environ.get('OPENROUTER_EVAL_OUT',str(ROOT/'evaluations/openrouter_qwen3-14b')))
LOCK=threading.Lock()
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 key=os.environ['OPENROUTER_API_KEY']
 source=ROOT/'data/test.jsonl'
 config={'model':MODEL,'test_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'temperature':0,'reasoning':json.loads(os.environ.get('OPENROUTER_REASONING','{"enabled":false}')),'limits':{'log_parsing':128,'anomaly_detection':8,'irs':1024},'workers':4}
 config['limits'].update(json.loads(os.environ.get('OPENROUTER_LIMIT_OVERRIDES','{}')))
 if os.environ.get('OPENROUTER_AD_SUFFIX'):config['anomaly_instruction_suffix']=os.environ['OPENROUTER_AD_SUFFIX']
 cp=OUT/'configuration.json'
 if cp.exists() and json.loads(cp.read_text())!=config: raise RuntimeError('Configuration mismatch')
 cp.write_text(json.dumps(config,indent=2))
 rows=[json.loads(l) for l in source.open()]
 path=OUT/'predictions.jsonl'
 existing={}
 if path.exists():
  for l in path.read_text().splitlines():
   try:
    r=json.loads(l);existing[r['id']]=r
   except json.JSONDecodeError: pass
  path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in existing.values()))
 def run(row):
  task=row['task'] if row['task'] in config['limits'] else 'irs'
  payload={'model':MODEL,'messages':[{'role':'user','content':row['instruction']+(config.get('anomaly_instruction_suffix','') if task=='anomaly_detection' else '')+'\n\n'+row['input']}],'temperature':0,'max_tokens':config['limits'][task],'reasoning':config['reasoning']}
  for attempt in range(5):
   try:
    req=Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urlopen(req,timeout=240) as res: body=json.load(res)
    if 'error' in body: raise RuntimeError(str(body['error']))
    choice=body['choices'][0]
    if not choice['message'].get('content'): raise RuntimeError('Empty output')
    result={'id':row['id'],'task':row['task'],'domain':row['domain'],'input':row['input'],'reference':row['output'],'prediction':choice['message']['content'].strip(),'prompt_truncated':False,'output_limit_reached':choice.get('finish_reason')=='length','response':body,'request':payload}
    with LOCK:
     with path.open('a') as f: f.write(json.dumps(result,ensure_ascii=False)+'\n')
    return True
   except HTTPError as e:
    if e.code in (400,401,402,403,404,422): raise RuntimeError('Fatal OpenRouter HTTP '+str(e.code)+': '+e.read().decode()[:1000]) from None
    error='HTTP '+str(e.code)
   except Exception as e: error=str(e)[:500]
   time.sleep(min(30,2**attempt))
  with LOCK:
   with (OUT/'errors.jsonl').open('a') as f:f.write(json.dumps({'id':row['id'],'error':error})+'\n')
  return False
 pending=[r for r in rows if r['id'] not in existing]
 (OUT/'status.json').write_text(json.dumps({'status':'running','total':len(rows),'previous':len(existing)}))
 completed=len(existing);failed=0
 try:
  with cf.ThreadPoolExecutor(max_workers=4) as pool:
   # Bounded submission prevents a fatal auth/balance error from queuing the whole test.
   it=iter(pending); active={}
   for _ in range(4):
    r=next(it,None)
    if r:active[pool.submit(run,r)]=r['id']
   while active:
    done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
    for future in done:
     active.pop(future);ok=future.result();completed+=int(ok);failed+=int(not ok)
     (OUT/'status.json').write_text(json.dumps({'status':'running','completed':completed,'failed':failed,'total':len(rows)}))
     r=next(it,None)
     if r:active[pool.submit(run,r)]=r['id']
  (OUT/'status.json').write_text(json.dumps({'status':'complete' if not failed else 'incomplete','completed':completed,'failed':failed,'total':len(rows)}))
 except Exception as e:
  (OUT/'status.json').write_text(json.dumps({'status':'failed','error':str(e),'completed':completed,'total':len(rows)}));raise
if __name__=='__main__':main()
