import json,sys,time
from pathlib import Path
import torch
from transformers import TrainerCallback
from llamafactory.train.tuner import run_exp
R=Path(__file__).resolve().parents[1]
class Progress(TrainerCallback):
 def on_train_begin(self,args,state,control,**kw):self.started=time.time()
 def on_log(self,args,state,control,logs=None,**kw):
  record={'step':state.global_step,'total_steps':state.max_steps,'epoch':state.epoch,'elapsed_seconds':time.time()-self.started,'memory_gb':torch.cuda.max_memory_allocated()/2**30,**(logs or {})}
  with (Path(args.output_dir)/'progress.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  print('TEACHER_PROGRESS',json.dumps(record),flush=True)
config=json.loads(Path(sys.argv[1]).read_text());run_exp(config,callbacks=[Progress()])
