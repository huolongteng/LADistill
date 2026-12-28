from common import *
import argparse,statistics,collections,math,gc
import torch
parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['teacher','student_bf16','student_nf4'],required=True);args=parser.parse_args()
name=args.model;dest=R/'results'/name;dest.mkdir(parents=True,exist_ok=True)
rows=[json.loads(l) for l in (R/'samples.jsonl').open()]
identity=json.loads((R/'identity.json').read_text());identity.update(model=name,sample_manifest_sha=sha(R/'sample_manifest.json'),protocol_sha=sha(R/'environment.json'))
if (dest/'identity.json').exists():assert json.loads((dest/'identity.json').read_text())==identity
write(dest/'identity.json',identity)
start=time.perf_counter();model,tok=load(name);torch.cuda.synchronize();load_seconds=time.perf_counter()-start
logical_student=json.loads((R/'models/student_bf16/complete.json').read_text())['logical_parameters']
if name=='teacher':
 files=list((ROOT/'models/gemma-3-4b-it').glob('*.safetensors'))+list((ROOT/'models/gemma-3-4b-it-log-teacher-lora').glob('*.safetensors'))
 parameters=sum(p.numel() for p in model.parameters());text_parameters=sum(p.numel() for n,p in model.named_parameters() if 'vision_tower' not in n and 'multi_modal_projector' not in n)
else:
 files=list((R/'models'/name).glob('*.safetensors'));parameters=logical_student;text_parameters=parameters
write(dest/'resources.json',{'logical_parameter_count':parameters,'text_parameter_count':text_parameters,'deployment_weight_bytes':sum(p.stat().st_size for p in files),'weight_files':[str(p) for p in files],'loaded_cuda_allocated_bytes':torch.cuda.memory_allocated(),'loaded_cuda_reserved_bytes':torch.cuda.memory_reserved(),'model_load_seconds':load_seconds,'model_memory_footprint_bytes':model.get_memory_footprint(),'linear4bit_modules':sum(type(m).__name__=='Linear4bit' for m in model.modules()),'parameter_elements_by_storage_dtype':dict(collections.Counter({str(dtype):sum(p.numel() for p in model.parameters() if p.dtype==dtype) for dtype in {p.dtype for p in model.parameters()}}))})
# Uniform warm-up: three forward/generation calls, excluded from measurements.
for t in LIMITS:
 row=next(r for r in rows if task(r)==t);enc=tok([prompt(tok,row)],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
 with torch.inference_mode():warm=model.generate(**enc,max_new_tokens=min(16,LIMITS[t]),do_sample=False,use_cache=True,pad_token_id=106)
 del warm,enc
 torch.cuda.synchronize()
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
     torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
     texts=[prompt(tok,r) for r in batch]
     enc=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
     with torch.inference_mode():out=model.generate(**enc,max_new_tokens=LIMITS[t],do_sample=False,use_cache=True,pad_token_id=106)
     generated=out[:,enc['input_ids'].shape[1]:];answers=tok.batch_decode(generated,skip_special_tokens=True)
     torch.cuda.synchronize();elapsed=time.perf_counter()-began
     record={'key':key,'status':'ok','task':t,'batch_size':batch_size,'repetition':repetition,'ids':ids,'seconds':elapsed,'input_tokens':enc['attention_mask'].sum(1).tolist(),'output_tokens':[],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'predictions':answers}
     for tokens in generated.cpu().tolist():record['output_tokens'].append(tokens.index(106)+1 if 106 in tokens else len(tokens))
    except torch.cuda.OutOfMemoryError as error:
     record={'key':key,'status':'OOM','task':t,'batch_size':batch_size,'repetition':repetition,'ids':ids,'error':str(error)}
    finally:
     if out is not None:del out
     if enc is not None:del enc
    existing[key]=record
    with path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    write(dest/'status.json',{'status':'benchmarking','records':len(existing),'batch_size':batch_size,'repetition':repetition,'task':t})
    if record['status']=='OOM':gc.collect();torch.cuda.empty_cache()
    print('BENCH',name,len(existing),batch_size,t,record['status'],flush=True)
summary={}
for b in [1,4]:
 for t in LIMITS:
  all_records=[v for v in existing.values() if v['batch_size']==b and v['task']==t];ok=[v for v in all_records if v['status']=='ok']
  times=sorted(v['seconds'] for v in ok);seconds=sum(times);count=sum(len(v['ids']) for v in ok)
  summary[f'{t}_batch{b}']={'successful_requests':count,'measured_batches':len(ok),'oom_batches':len(all_records)-len(ok),'median_batch_seconds':statistics.median(times) if times else None,'p95_batch_seconds':times[max(0,math.ceil(.95*len(times))-1)] if times else None,'requests_per_second':count/seconds if seconds else None,'output_tokens_per_second':sum(sum(v['output_tokens']) for v in ok)/seconds if seconds else None,'mean_input_tokens':sum(sum(v['input_tokens']) for v in ok)/count if count else None,'mean_output_tokens':sum(sum(v['output_tokens']) for v in ok)/count if count else None,'peak_allocated_bytes':max((v['peak_allocated_bytes'] for v in ok),default=None),'peak_reserved_bytes':max((v['peak_reserved_bytes'] for v in ok),default=None)}
write(dest/'summary.json',summary);write(dest/'status.json',{'status':'complete','records':len(existing)})
