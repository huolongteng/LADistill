"""LLaMA-Factory native workflow with an explicit pure-KL loss extension."""
import os,json,sys,time,gc
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from okd_core import attach_online, objectives
from transformers import AutoModelForImageTextToText,AutoTokenizer,BitsAndBytesConfig,TrainerCallback
from peft import PeftModel
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
from llamafactory.train.sft import workflow
from llamafactory.train.tuner import run_exp

# Snapshot primitive TrainerState fields without dataclasses.asdict's deepcopy
# traversal, which failed while a dictionary was mutated during checkpoint5400.
from transformers.trainer_callback import TrainerState
import dataclasses

def safe_state_to_json(self,path):
 def snapshot(value):
  if isinstance(value,dict):return {k:snapshot(v) for k,v in value.copy().items()}
  if isinstance(value,(list,tuple)):return [snapshot(v) for v in list(value)]
  return value
 payload={f.name:snapshot(getattr(self,f.name)) for f in dataclasses.fields(self)}
 target=Path(path);temporary=target.with_suffix('.json.tmp')
 temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
 json.loads(temporary.read_text());temporary.replace(target)
TrainerState.save_to_json=safe_state_to_json
R=Path(__file__).resolve().parents[1];ROOT=R.parent;T=2.0;VOCAB=262144
class PureKDTrainer(CustomSeq2SeqTrainer):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  student_tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/gemma-3-270m-it')
  teacher_tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/gemma-3-4b-it-log-teacher-lora')
  assert student_tokenizer.get_vocab()==teacher_tokenizer.get_vocab(),'Token-ID maps differ'
  q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
  base=AutoModelForImageTextToText.from_pretrained(ROOT/'models/gemma-3-4b-it',torch_dtype=torch.bfloat16,quantization_config=q,device_map={'':0},attn_implementation='sdpa')
  self.teacher=PeftModel.from_pretrained(base,ROOT/'models/gemma-3-4b-it-log-teacher-lora').get_base_model()
  self.teacher.requires_grad_(False);self.teacher.eval();self.teacher.config.use_cache=False
  assert self.model.lm_head.weight.shape[0]==VOCAB
  assert self.teacher.lm_head.weight.shape[0]==262208
  self.model_accepts_loss_kwargs=False
  probe=teacher_tokenizer('Online teacher initial-output check.',return_tensors='pt').to('cuda')
  with torch.no_grad():before=self.teacher(**probe,use_cache=False).logits[:,-1,:].detach()
  self.online_parameters=attach_online(self.teacher)
  with torch.no_grad():after=self.teacher(**probe,use_cache=False).logits[:,-1,:].detach()
  torch.testing.assert_close(before,after,rtol=0,atol=0)
  (R/'teacher_initial_equivalence.json').write_text(json.dumps({'exact_logits_equal':True,'max_difference':float((before-after).abs().max())}))
  del before,after,probe
  self.teacher.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  self.teacher.enable_input_require_grads()
  self.teacher.train()
  # Preserve the old adapter's deterministic evaluation behavior.
  for module in self.teacher.modules():
   if isinstance(module,torch.nn.Dropout):module.eval()
  self.last_components={}
  (R/'trainable_parameters.json').write_text(json.dumps({'teacher_online':sum(p.numel() for p in self.online_parameters.values()),'student':sum(p.numel() for p in self.model.parameters()),'teacher_original_frozen':True},indent=2))
 def create_optimizer(self):
  optimizer=super().create_optimizer()
  if not any(g.get('online_teacher',False) for g in optimizer.param_groups):
   optimizer.add_param_group({'params':list(self.online_parameters.values()),'lr':1e-5,'weight_decay':self.args.weight_decay,'online_teacher':True})
  return optimizer
 def _save_checkpoint(self,model,trial):
  super()._save_checkpoint(model,trial)
  path=Path(self.args.output_dir)/f'checkpoint-{self.state.global_step}'
  torch.save({k:p.detach().cpu() for k,p in self.online_parameters.items()},path/'teacher_online.pt')
  (path/'okd_complete.json').write_text(json.dumps({'step':self.state.global_step}))
 def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
  super()._load_from_checkpoint(resume_from_checkpoint,model=model)
  values=torch.load(Path(resume_from_checkpoint)/'teacher_online.pt',map_location='cpu',weights_only=True)
  assert set(values)==set(self.online_parameters)
  for name,p in self.online_parameters.items():p.data.copy_(values[name].to(p.device))
 def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None,**kwargs):
  # Labels provide only the answer-position mask; no hard-label CE is computed.
  labels=inputs['labels'];mask=labels[:,1:].ne(-100)
  assert mask.any() and int(inputs['input_ids'].max())<VOCAB
  student=self.accelerator.unwrap_model(model)
  from contextlib import nullcontext
  context=torch.autograd.graph.save_on_cpu(pin_memory=True) if inputs['input_ids'].shape[1]>8192 else nullcontext()
  with context,torch.autocast('cuda',dtype=torch.bfloat16):
   args={k:inputs[k] for k in ['input_ids','attention_mask','position_ids'] if k in inputs}
   sh=student.model(**args,use_cache=False).last_hidden_state
   th=self.teacher.model.language_model(**args,use_cache=False).last_hidden_state
   sh=sh[:,:-1][mask];th=th[:,:-1][mask];n=len(sh)
   targets=labels[:,1:][mask]
   loss_s=sh.sum()*0;loss_t=th.sum()*0
   total=sh.sum()*0
   for start in range(0,n,32):
    end=min(n,start+32)
    def kl(hs,ht,y):
     sl=student.lm_head(hs).float()
     tl=F.linear(ht,self.teacher.lm_head.weight[:VOCAB]).float()
     return objectives(sl,tl,y,temperature=T,alpha=0.3)
    ls,lt=checkpoint(kl,sh[start:end],th[start:end],targets[start:end],use_reentrant=False)
    loss_s=loss_s+ls*(end-start)/n;loss_t=loss_t+lt*(end-start)/n
   total=loss_s+loss_t
   self.last_components={'student_kl':float(loss_s.detach()),'teacher_loss':float(loss_t.detach()),'optimizer_step':self.state.global_step}
   (R/'loss_components.json').write_text(json.dumps(self.last_components))
  if not torch.isfinite(total):raise RuntimeError('Nonfinite pure-KL loss')
  return (total,{'loss':total}) if return_outputs else total
 def save_model(self,*args,**kwargs):
  if os.environ.get('KD_PROFILE')=='1':return
  return super().save_model(*args,**kwargs)
class Progress(TrainerCallback):
 def on_train_begin(self,args,state,control,**kw):
  self.began=time.monotonic();state.save_steps=args.save_steps
 def on_pre_optimizer_step(self,args,state,control,**kw):
  params=[p for g in kw['optimizer'].param_groups if g.get('online_teacher',False) for p in g['params']]
  torch.nn.utils.clip_grad_norm_(params,args.max_grad_norm)
 def on_train_end(self,args,state,control,**kw):
  groups=[g for g in kw['optimizer'].param_groups if g.get('online_teacher',False)]
  assert len(groups)==1
  magnitude=sum(float(p.detach().abs().sum()) for p in groups[0]['params'][1::2])
  assert magnitude>0,'Teacher online B must change from zero after nonzero-LR updates'
  (R/'teacher_update_verified.json').write_text(json.dumps({'nonzero_B_sum':magnitude,'steps':state.global_step}))
 def on_log(self,args,state,control,logs=None,**kw):
  record={'status':'profiling' if os.environ.get('KD_PROFILE')=='1' else 'training','step':state.global_step,'total_steps':state.max_steps,'epoch':state.epoch,'seconds':time.monotonic()-self.began,'gpu_peak_gib':torch.cuda.max_memory_allocated()/2**30,'micro_batch':args.per_device_train_batch_size,'gradient_accumulation':args.gradient_accumulation_steps,**(logs or {})}
  (R/'training_status.json').write_text(json.dumps(record,indent=2))
  with (Path(args.output_dir)/'progress.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  print('PURE_KD',json.dumps(record),flush=True)
# Include online adapter in final artifacts; checkpoints also retain its optimizer state.
original_save_model=PureKDTrainer.save_model
def save_with_teacher(self,*args,**kwargs):
 result=original_save_model(self,*args,**kwargs)
 if os.environ.get('KD_PROFILE')!='1':
  directory=Path(args[0] if args else kwargs.get('output_dir') or self.args.output_dir)
  torch.save({k:p.detach().cpu() for k,p in self.online_parameters.items()},directory/'teacher_online.pt')
 return result
PureKDTrainer.save_model=save_with_teacher
workflow.CustomSeq2SeqTrainer=PureKDTrainer
run_exp(json.loads(Path(sys.argv[1]).read_text()),callbacks=[Progress()])
