from common import *
import os,random,collections,gc,importlib.metadata
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
source=ROOT/'data/test.jsonl';tok=AutoTokenizer.from_pretrained(STUDENT,local_files_only=True)
identity={'student_weight_sha256':sha(STUDENT/'model.safetensors'),'test_sha256':sha(source),'quantization':'bitsandbytes NF4 + double quant; BF16 compute; linear layers only, embeddings/lm_head retained by framework','seed':20261201}
if (R/'identity.json').exists():assert json.loads((R/'identity.json').read_text())==identity
write(R/'identity.json',identity)
for name in ['student_bf16','student_nf4']:
 out=R/'models'/name
 if (out/'complete.json').exists():continue
 kwargs={}
 if name=='student_nf4':kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
 m=AutoModelForCausalLM.from_pretrained(STUDENT,torch_dtype=torch.bfloat16,local_files_only=True,device_map={'':0},attn_implementation='sdpa',**kwargs)
 configure(m)
 ids=tok('Log inference check.',return_tensors='pt').to('cuda')
 with torch.inference_mode():before=m.generate(**ids,max_new_tokens=12,do_sample=False,pad_token_id=106)
 before=before.cpu();parameter_count=m.num_parameters() if name=='student_bf16' else None
 m.save_pretrained(out,safe_serialization=True);tok.save_pretrained(out)
 del m;gc.collect();torch.cuda.empty_cache()
 m=AutoModelForCausalLM.from_pretrained(out,torch_dtype=torch.bfloat16,local_files_only=True,device_map={'':0},attn_implementation='sdpa');configure(m)
 with torch.inference_mode():after=m.generate(**ids,max_new_tokens=12,do_sample=False,pad_token_id=106).cpu()
 assert torch.equal(before,after),'Serialization round-trip changed smoke generation'
 write(out/'complete.json',{'reloaded_generation_identical':True,'logical_parameters':parameter_count,'weights_bytes':sum(p.stat().st_size for p in out.glob('*.safetensors')),'linear4bit_modules':sum(type(x).__name__=='Linear4bit' for x in m.modules())})
 del m,ids;gc.collect();torch.cuda.empty_cache()
rows=[json.loads(l) for l in source.open()];rng=random.Random(20261201);selected=[]
for t in LIMITS:
 groups=collections.defaultdict(list)
 for row in rows:
  if task(row)!=t:continue
  key=row.get('domain','') if t=='log_parsing' else (row.get('domain',''),row['output']) if t=='anomaly_detection' else (row['task'],row.get('source',''))
  groups[str(key)].append(row)
 # Round-robin categories and length quartiles, seeded; no prediction-based selection.
 buckets=[]
 for key,group in sorted(groups.items()):
  group.sort(key=lambda x:len(tok.encode(prompt(tok,x),add_special_tokens=False)))
  for q in range(4):
   bucket=group[len(group)*q//4:len(group)*(q+1)//4];rng.shuffle(bucket)
   if bucket:buckets.append(bucket)
 count=0
 while count<100:
  for bucket in buckets:
   if bucket and count<100:selected.append(bucket.pop());count+=1
 assert count==100
assert len({r['id'] for r in selected})==300
write(R/'sample_manifest.json',{'seed':20261201,'selection':'task100 each; category/length quartile round robin; no prediction-based filtering','ids':[r['id'] for r in selected]})
(R/'samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
write(R/'environment.json',{'gpu':torch.cuda.get_device_name(),'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft','bitsandbytes']},'limits':LIMITS,'batch_sizes':[1,4],'batch1_repetitions':3,'batch4_repetitions':1,'precision':'BF16 teacher/student; NF4 student BF16 compute','backend':'Transformers SDPA, dynamic KV cache, compile disabled','timing':'CUDA synchronized wall clock includes tokenization, transfers, generation and decode; excludes model loading','teacher_adapter':'original frozen PEFT adapter unmerged, no OKD online adapter'})
print('PREPARED',identity,flush=True)
