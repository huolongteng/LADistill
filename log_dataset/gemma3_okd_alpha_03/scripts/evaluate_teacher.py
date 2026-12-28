"""Download pinned adapter/base and evaluate frozen tests with adaptive batches."""
import os,json,time,hashlib,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'gemma3_okd_alpha_03/evaluations/student_kd'
OUT.mkdir(parents=True,exist_ok=True)
def status(**kw):
 (OUT/'status.json').write_text(json.dumps(kw,ensure_ascii=False,indent=2))
def main():
 import torch
 from huggingface_hub import snapshot_download,HfApi
 from transformers import AutoTokenizer,AutoModelForImageTextToText
 from peft import PeftModel
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True);args=parser.parse_args()
 global OUT
 pipeline=ROOT/'gemma3_okd_alpha_03'
 OUT=pipeline/'evaluations'/'teacher_online';OUT.mkdir(parents=True,exist_ok=True)
 adapter=str(pipeline/'runs'/args.stage/'final')
 revision='local-final';base=str(ROOT/'models/gemma-3-4b-it');info=type('Info',(),{'sha':'downloaded-main'})()
 ac={'base_model_name_or_path':base}
 basepath=base
 source=ROOT/'data/test.jsonl'
 config={'adapter':adapter,'adapter_revision':revision,'recorded_base':ac['base_model_name_or_path'],'loaded_base':base,'base_revision':info.sha,'test_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'thinking':False,'teacher_quantization':'NF4 BF16, same as OKD training; previous remote teacher test was BF16','dtype':'bfloat16','limits':{'log_parsing':128,'anomaly_detection':8,'irs':1024},'truncation':False}
 cp=OUT/'configuration.json'
 if cp.exists() and json.loads(cp.read_text())!=config:raise RuntimeError('Existing evaluation differs')
 cp.write_text(json.dumps(config,indent=2))
 status(status='loading')
 tokenizer=AutoTokenizer.from_pretrained(adapter if (Path(adapter)/'tokenizer.json').exists() else basepath,padding_side='left')
 tokenizer.pad_token=tokenizer.eos_token
 torch.backends.cuda.matmul.allow_tf32=True
 if args.stage=='teacher_lora':
  from transformers import BitsAndBytesConfig
  q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
  model=AutoModelForImageTextToText.from_pretrained(basepath,quantization_config=q,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
  model=PeftModel.from_pretrained(model,adapter)
 else:
  from transformers import BitsAndBytesConfig
  from okd_core import attach_online
  q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
  model=AutoModelForImageTextToText.from_pretrained(ROOT/'models/gemma-3-4b-it',quantization_config=q,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True)
  model=PeftModel.from_pretrained(model,ROOT/'models/gemma-3-4b-it-log-teacher-lora').get_base_model()
  model.requires_grad_(False)
  online=attach_online(model)
  values=torch.load(Path(adapter)/'teacher_online.pt',map_location='cpu',weights_only=True)
  assert set(values)==set(online)
  for name,p in online.items():p.data.copy_(values[name].to(p.device))
  model.requires_grad_(False)
 model.eval()
 assert tokenizer.eos_token_id==106
 model.generation_config.eos_token_id=106
 model.generation_config.cache_implementation='dynamic'
 model.generation_config.disable_compile=True
 rows=[json.loads(l) for l in source.open()];predpath=OUT/'predictions.jsonl';existing={}
 if predpath.exists():
  for l in predpath.read_text().splitlines():
   try:r=json.loads(l);existing[r['id']]=r
   except json.JSONDecodeError:pass
  predpath.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in existing.values()))
 pending=[]
 for row in rows:
  if row['id'] in existing:continue
  text=tokenizer.apply_chat_template([{'role':'user','content':row['instruction']+'\n\n'+row['input']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  row['_len']=len(tokenizer.encode(text,add_special_tokens=False));row['_truncated']=False
  if False:
   taskname=row['task'] if row['task'] in config['limits'] else 'irs';budget=8192-config['limits'][taskname]
   ids=tokenizer.encode(text,add_special_tokens=False)
   if len(ids)>budget:
    text=tokenizer.decode(ids[:512]+ids[-(budget-512):]);row['_truncated']=True
  row['_text']=text;pending.append(row)
 def task(r):return r['task'] if r['task'] in config['limits'] else 'irs'
 pending.sort(key=lambda r:(task(r),r['_len']))
 began=time.monotonic();done=len(existing)
 def generate(batch):
  nonlocal done
  t=task(batch[0]);limit=config['limits'][t]
  enc=tokenizer([r['_text'] for r in batch],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
  try:
   with torch.inference_mode():out=model.generate(**enc,max_new_tokens=limit,do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id)
   ids=out[:,enc['input_ids'].shape[1]:];texts=tokenizer.batch_decode(ids,skip_special_tokens=True)
   with predpath.open('a') as f:
    for r,text,tokens in zip(batch,texts,ids):
     record={k:v for k,v in r.items() if not k.startswith('_')};record['reference']=record.pop('output');record.update(prediction=text.strip(),prompt_tokens=r['_len'],prompt_truncated=r['_truncated'],output_limit_reached=not bool((tokens==tokenizer.eos_token_id).any().item()))
     f.write(json.dumps(record,ensure_ascii=False)+'\n');existing[r['id']]=record;done+=1
  except torch.cuda.OutOfMemoryError:
   if len(batch)==1:raise
   del enc;gc.collect();torch.cuda.empty_cache();mid=len(batch)//2;generate(batch[:mid]);generate(batch[mid:])
 index=0
 while index<len(pending):
  first=pending[index];n=min(32,max(1,8192//(first['_len']+config['limits'][task(first)])))
  batch=[]
  for r in pending[index:index+n]:
   if task(r)!=task(first) or (r['_len']+config['limits'][task(r)])*(len(batch)+1)>8192:break
   batch.append(r)
  if not batch:batch=[first]
  generate(batch);index+=len(batch)
  status(status='running',completed=done,total=len(rows),elapsed_seconds=round(time.monotonic()-began,1))
  print('PROGRESS',done,len(rows),flush=True)
 import sys
 sys.path.insert(0,str(ROOT/'training'))
 import evaluate
 evaluate.variable_indices=lambda *args:None
 from evaluate import summarize
 metrics=summarize(list(existing.values()))
 for domain in metrics['log_parsing'].values():
  domain.pop('variable_token_f1_on_aligned',None);domain.pop('token_alignment_coverage',None)
 (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
 status(status='complete',completed=done,total=len(rows))
if __name__=='__main__':
 try:main()
 except Exception as e:status(status='failed',error=str(e));raise
