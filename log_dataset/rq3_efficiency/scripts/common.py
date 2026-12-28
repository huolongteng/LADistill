import json,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];ROOT=R.parent
STUDENT=ROOT/'gemma3_okd_alpha_03/runs/student_kd/final'
LIMITS={'log_parsing':128,'anomaly_detection':8,'irs':1024}
def write(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def task(row):return row['task'] if row['task'] in LIMITS else 'irs'
def configure(model):
 model.eval();model.generation_config.eos_token_id=106;model.generation_config.pad_token_id=106;model.generation_config.cache_implementation='dynamic';model.generation_config.disable_compile=True
 return model

def load(name):
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM,AutoModelForImageTextToText
 from peft import PeftModel
 tok=AutoTokenizer.from_pretrained(STUDENT,local_files_only=True,padding_side='left');tok.pad_token=tok.eos_token
 assert tok.eos_token_id==106
 if name=='teacher':
  model=AutoModelForImageTextToText.from_pretrained(ROOT/'models/gemma-3-4b-it',torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True)
  model=PeftModel.from_pretrained(model,ROOT/'models/gemma-3-4b-it-log-teacher-lora').get_base_model()
 else:
  model=AutoModelForCausalLM.from_pretrained(R/'models'/('student_nf4' if name=='student_nf4' else 'student_bf16'),torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True)
 return configure(model),tok

def prompt(tok,row):return tok.apply_chat_template([{'role':'user','content':row['instruction']+'\n\n'+row['input']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
