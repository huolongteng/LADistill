import os,json,time,hashlib,collections,gc
from pathlib import Path
import torch
from transformers import AutoTokenizer,Gemma3ForConditionalGeneration
from peft import PeftModel
import metrics_common
R=Path(__file__).resolve().parents[1];out=R/'evaluation';out.mkdir(exist_ok=True)
metrics_common.variable_indices=lambda *args:None
rows=[json.loads(s) for s in (R/'raw/test.jsonl').open()]
tok=AutoTokenizer.from_pretrained(R/'runs/teacher',padding_side='left')
assert tok.eos_token_id==106,(tok.eos_token,tok.eos_token_id)
base=Gemma3ForConditionalGeneration.from_pretrained(R/'models/gemma-3-4b-it',torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map='cuda')
model=PeftModel.from_pretrained(base,R/'runs/teacher').merge_and_unload().eval()
limits={'log_parsing':128,'anomaly_detection':8,'irs':1024}
identity={'model_source':json.loads((R/'model_source.json').read_text()),'adapter_sha256':hashlib.sha256((R/'runs/teacher/adapter_model.safetensors').read_bytes()).hexdigest(),'test_sha256':hashlib.sha256((R/'raw/test.jsonl').read_bytes()).hexdigest(),'generation_limits':limits,'do_sample':False,'prompt_truncation':False}
identity_path=out/'identity.json'
if identity_path.exists():assert json.loads(identity_path.read_text())==identity
else:identity_path.write_text(json.dumps(identity,indent=2))
existing={}
pred=out/'predictions.jsonl'
if pred.exists():
 for line in pred.open():
  x=json.loads(line);existing[x['id']]=x
for row in rows:
 row['_task']=row['task'] if row['task'] in limits else 'irs'
 row['_prompt']=tok.apply_chat_template([{'role':'user','content':row['instruction']+'\n\n'+row['input']}],tokenize=False,add_generation_prompt=True)
 row['_length']=len(tok.encode(row['_prompt'],add_special_tokens=False))
 assert row['_length']+limits[row['_task']]<=32768
remaining=sorted([r for r in rows if r['id'] not in existing],key=lambda r:(r['_task'],r['_length']))
def generate(batch):
 limit=limits[batch[0]['_task']]
 encoded=tok([r['_prompt'] for r in batch],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
 with torch.inference_mode():
  gen=model.generate(**encoded,max_new_tokens=limit,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=106,logits_to_keep=1)
 ids=gen[:,encoded['input_ids'].shape[1]:];texts=tok.batch_decode(ids,skip_special_tokens=True)
 return [{'id':r['id'],'task':r['task'],'domain':r['domain'],'input':r['input'],'reference':r['output'],'prediction':text.strip(),'prompt_tokens':r['_length'],'prompt_truncated':False,'output_limit_reached':not bool((tokens==106).any().item()) and len(tokens)>=limit} for r,text,tokens in zip(batch,texts,ids)]
started=time.time();i=0;batch_cap=64
with pred.open('a',buffering=1) as f:
 while i<len(remaining):
  first=remaining[i];b=[];budget=32000
  for row in remaining[i:i+batch_cap]:
   if row['_task']!=first['_task'] or (len(b)+1)*(row['_length']+limits[row['_task']])>budget:break
   b.append(row)
  if not b:b=[first]
  try:records=generate(b)
  except torch.cuda.OutOfMemoryError:
   gc.collect();torch.cuda.empty_cache()
   if len(b)==1:raise
   batch_cap=max(1,len(b)//2);continue
  for record in records:f.write(json.dumps(record,ensure_ascii=False)+'\n');existing[record['id']]=record
  i+=len(b)
  (R/'evaluation/progress.json').write_text(json.dumps({'completed':len(existing),'total':len(rows),'seconds':time.time()-started}))
  if i%100<len(b):print('EVAL_PROGRESS',len(existing),'/',len(rows),flush=True)
assert set(existing)=={r['id'] for r in rows}
summary=metrics_common.summarize(list(existing.values()))
for v in summary['log_parsing'].values():
 v.pop('variable_token_f1_on_aligned',None);v.pop('token_alignment_coverage',None)
summary['configuration']=identity
(out/'metrics.json').write_text(json.dumps(summary,indent=2));(out/'complete.json').write_text(json.dumps({'evaluated':len(rows)}))
print('EVAL_COMPLETE',json.dumps(summary),flush=True)
