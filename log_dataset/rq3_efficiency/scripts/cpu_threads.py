from common import *
import torch,statistics,os,gc
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_interop_threads(1)
tok=AutoTokenizer.from_pretrained(STUDENT,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(R/'models/student_bf16',torch_dtype=torch.float32,device_map={'':'cpu'},local_files_only=True,attn_implementation='sdpa');configure(model)
rows=[json.loads(l) for l in (R/'samples.jsonl').open()];row=next(x for x in rows if task(x)=='log_parsing');enc=tok(prompt(tok,row),return_tensors='pt',add_special_tokens=False)
results={}
for threads in [1,4,6]:
 torch.set_num_threads(threads)
 with torch.inference_mode():model.generate(**enc,max_new_tokens=8,do_sample=False,pad_token_id=106)
 times=[]
 for rep in range(3):
  begin=time.perf_counter()
  with torch.inference_mode():model.generate(**enc,max_new_tokens=8,do_sample=False,pad_token_id=106)
  times.append(time.perf_counter()-begin)
 results[threads]=statistics.median(times);print('THREADS',threads,results[threads],flush=True)
best=min(results,key=results.get)
write(R/'cpu_threads.json',{'threads':best,'median_seconds':results,'method':'same parsing prompt, max8 generation tokens; one warmup and three repeats; choose lowest median; performance probe only, not full benchmark'})
