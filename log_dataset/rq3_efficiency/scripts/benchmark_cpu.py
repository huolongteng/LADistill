from common import *
import argparse,statistics,collections,math,gc
import torch
import resource,psutil,subprocess,importlib.metadata
from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText,BitsAndBytesConfig
from peft import PeftModel
parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['student','student_nf4','teacher'],default='student');cli=parser.parse_args()
name={'student':'student_cpu_fp32','student_nf4':'student_cpu_nf4','teacher':'teacher_cpu_fp32'}[cli.model];dest=R/'results'/name;dest.mkdir(parents=True,exist_ok=True)
threads=json.loads((R/'cpu_threads.json').read_text())['threads']
torch.set_num_threads(threads);torch.set_num_interop_threads(1)
write(dest/'environment.json',{'cpu':subprocess.check_output(['lscpu'],text=True),'dtype':'float32 compute; NF4 linear weights only for student_cpu_nf4','threads':threads,'interop_threads':1,'cuda_visible_devices':__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),'backend':'Transformers SDPA on CPU; NF4 linear weights for student_cpu_nf4; same 300 samples, limits, repetitions and batches as GPU','memory':'process RSS includes runtime and model; cumulative high-water RSS is not a per-request allocation peak','versions':{x:importlib.metadata.version(x) for x in ['torch','transformers']}})
rows=[json.loads(l) for l in (R/'samples.jsonl').open()]
identity=json.loads((R/'identity.json').read_text());identity.update(cpu_threads=threads,cpu_dtype='float32',model=name,sample_manifest_sha=sha(R/'sample_manifest.json'),protocol_sha=sha(R/'environment.json'))
if (dest/'identity.json').exists():assert json.loads((dest/'identity.json').read_text())==identity
write(dest/'identity.json',identity)
start=time.perf_counter()
if cli.model=='teacher':
 model=AutoModelForImageTextToText.from_pretrained(ROOT/'models/gemma-3-4b-it',torch_dtype=torch.float32,device_map={'':'cpu'},attn_implementation='sdpa',local_files_only=True)
 model=PeftModel.from_pretrained(model,ROOT/'models/gemma-3-4b-it-log-teacher-lora',device_map={'':'cpu'}).get_base_model()
 files=list((ROOT/'models/gemma-3-4b-it').glob('*.safetensors'))+list((ROOT/'models/gemma-3-4b-it-log-teacher-lora').glob('*.safetensors'))
 parameters=sum(p.numel() for p in model.parameters())
else:
 kwargs={}
 if cli.model=='student_nf4':kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float32)
 folder=R/'models'/('student_nf4' if cli.model=='student_nf4' else 'student_bf16')
 model=AutoModelForCausalLM.from_pretrained(folder,torch_dtype=torch.float32,device_map={'':'cpu'},attn_implementation='sdpa',local_files_only=True,**kwargs)
 files=list(folder.glob('*.safetensors'));parameters=json.loads((R/'models/student_bf16/complete.json').read_text())['logical_parameters']
for module in model.modules():
 if type(module).__name__=='Linear4bit':
  module.compute_dtype=torch.float32;module.compute_type_is_set=True
configure(model);tok=AutoTokenizer.from_pretrained(STUDENT,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
load_seconds=time.perf_counter()-start
write(dest/'resources.json',{'logical_parameter_count':parameters,'deployment_weight_bytes':sum(p.stat().st_size for p in files),'working_compute_dtype':'float32','model_parameter_storage_bytes':sum(p.numel()*p.element_size() for p in model.parameters()),'loaded_process_rss_bytes':psutil.Process().memory_info().rss,'model_load_seconds':load_seconds,'linear4bit_modules':sum(type(m).__name__=='Linear4bit' for m in model.modules())})
# Uniform warm-up: three forward/generation calls, excluded from measurements.
for t in LIMITS:
 row=next(r for r in rows if task(r)==t);enc=tok([prompt(tok,row)],padding=True,add_special_tokens=False,return_tensors='pt')
 with torch.inference_mode():warm=model.generate(**enc,max_new_tokens=min(16,LIMITS[t]),do_sample=False,use_cache=True,pad_token_id=106)
 del warm,enc
 pass
path=dest/'measurements.jsonl';existing={}
if path.exists():
 for l in path.open():
  try:x=json.loads(l);existing[x['key']]=x
  except json.JSONDecodeError:pass
 path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in existing.values()))
for batch_size,reps in [(1,3),(4,1)]:
 for repetition in range(reps):
  for t in LIMITS:
   group=[r for r in rows if task(r)==t]
   if batch_size>1:group.sort(key=lambda r:len(tok.encode(prompt(tok,r),add_special_tokens=False)))
   for offset in range(0,len(group),batch_size):
    batch=group[offset:offset+batch_size];ids=[r['id'] for r in batch];key=json.dumps([batch_size,repetition,ids])
    if key in existing:continue
    enc=None;out=None
    try:
     began=time.perf_counter()
     texts=[prompt(tok,r) for r in batch]
     enc=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt')
     with torch.inference_mode():out=model.generate(**enc,max_new_tokens=LIMITS[t],do_sample=False,use_cache=True,pad_token_id=106)
     generated=out[:,enc['input_ids'].shape[1]:];answers=tok.batch_decode(generated,skip_special_tokens=True)
     elapsed=time.perf_counter()-began
     record={'key':key,'status':'ok','task':t,'batch_size':batch_size,'repetition':repetition,'ids':ids,'seconds':elapsed,'input_tokens':enc['attention_mask'].sum(1).tolist(),'output_tokens':[],'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'process_rss_bytes':psutil.Process().memory_info().rss,'predictions':answers}
     for tokens in generated.cpu().tolist():record['output_tokens'].append(tokens.index(106)+1 if 106 in tokens else len(tokens))
    except MemoryError as error:
     record={'key':key,'status':'MemoryError','task':t,'batch_size':batch_size,'repetition':repetition,'ids':ids,'error':str(error)}
    finally:
     if out is not None:del out
     if enc is not None:del enc
    existing[key]=record
    with path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    write(dest/'status.json',{'status':'benchmarking','records':len(existing),'batch_size':batch_size,'repetition':repetition,'task':t})
    if record['status']=='MemoryError':raise MemoryError(record['error'])
    print('BENCH',name,len(existing),batch_size,t,record['status'],flush=True)
summary={}
for b in [1,4]:
 for t in LIMITS:
  all_records=[v for v in existing.values() if v['batch_size']==b and v['task']==t];ok=[v for v in all_records if v['status']=='ok']
  times=sorted(v['seconds'] for v in ok);seconds=sum(times);count=sum(len(v['ids']) for v in ok)
  summary[f'{t}_batch{b}']={'successful_requests':count,'measured_batches':len(ok),'oom_batches':len(all_records)-len(ok),'median_batch_seconds':statistics.median(times) if times else None,'p95_batch_seconds':times[max(0,math.ceil(.95*len(times))-1)] if times else None,'requests_per_second':count/seconds if seconds else None,'output_tokens_per_second':sum(sum(v['output_tokens']) for v in ok)/seconds if seconds else None,'mean_input_tokens':sum(sum(v['input_tokens']) for v in ok)/count if count else None,'mean_output_tokens':sum(sum(v['output_tokens']) for v in ok)/count if count else None,'peak_process_rss_bytes':max((v['peak_process_rss_bytes'] for v in ok),default=None)}
write(dest/'summary.json',summary);write(dest/'status.json',{'status':'complete','records':len(existing)})

# Score only the fixed 300-sample subset; this is not a full-test score.
import sys
sys.path.insert(0,str(ROOT/'training'))
import evaluate
evaluate.variable_indices=lambda *args:None
scored=[]
for record in existing.values():
 if record['batch_size']==1 and record['repetition']==0 and record['status']=='ok':
  source=next(x for x in rows if x['id']==record['ids'][0]);scored.append({**source,'reference':source['output'],'prediction':record['predictions'][0].strip(),'prompt_truncated':False,'output_limit_reached':record['output_tokens'][0]>=LIMITS[record['task']]})
assert len(scored)==300
write(dest/'subset_quality.json',{'scope':'fixed stratified 300 samples only; not full test','metrics':evaluate.summarize(scored)})
