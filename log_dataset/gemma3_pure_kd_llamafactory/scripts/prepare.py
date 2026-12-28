import json,hashlib
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1];ROOT=R.parent;D=R/'data';D.mkdir(exist_ok=True)
rows=[json.loads(s) for s in (ROOT/'data/train.jsonl').open()];byid={r['id']:r for r in rows};manifest=json.loads((ROOT/'gemma3_h100_teacher/results/data/sampling_manifest.json').read_text())
assert len(byid)==len(rows)==15517
selected=[byid[i] for i in manifest['ids']];tok=AutoTokenizer.from_pretrained(ROOT/'models/gemma-3-270m-it');lengths=[]
with (D/'train.jsonl').open('w') as f:
 for row in selected:
  prompt=row['instruction']+'\n\n'+row['input'];ids=tok.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':row['output']}],tokenize=True)
  assert len(ids)<=32768 and max(ids)<262144;lengths.append(len(ids))
  f.write(json.dumps({'instruction':prompt,'input':'','output':row['output']},ensure_ascii=False)+'\n')
(D/'dataset_info.json').write_text(json.dumps({'logs':{'file_name':'train.jsonl','formatting':'alpaca','columns':{'prompt':'instruction','query':'input','response':'output'}}}))
(D/'sampling_manifest.json').write_text(json.dumps(manifest));(D/'audit.json').write_text(json.dumps({'n':len(selected),'max_length':max(lengths),'no_truncation':True,'same_sampling_as_teacher':True,'raw_train_sha256':hashlib.sha256((ROOT/'data/train.jsonl').read_bytes()).hexdigest()},indent=2));print('PREPARED',len(selected),'max_length',max(lengths),flush=True)
