import json,random,collections,hashlib
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1]; D=R/'data';D.mkdir(exist_ok=True)
rows=[json.loads(s) for s in (R/'raw/train.jsonl').open()]
pools=collections.defaultdict(list)
for row in rows:pools[row['task'] if row['task'] in ('log_parsing','anomaly_detection') else 'irs'].append(row)
rng=random.Random(20261120);tasks=sorted(pools)
selected=[rng.choice(pools[tasks[i%3]]) for i in range(len(rows))];rng.shuffle(selected)
def prompt(r):return r['instruction']+'\n\n'+r['input']
with (D/'train_balanced.jsonl').open('w') as f:
 for row in selected:f.write(json.dumps({'instruction':prompt(row),'input':'','output':row['output']},ensure_ascii=False)+'\n')
(D/'sampling_manifest.json').write_text(json.dumps({'seed':20261120,'method':'fixed equal-task sampling with replacement; raw pool preserved in full','pool':dict(collections.Counter(r['task'] for r in rows)),'draws':len(selected),'unique_source_ids':len(set(r['id'] for r in selected)),'ids':[r['id'] for r in selected]},ensure_ascii=False))
(D/'dataset_info.json').write_text(json.dumps({'logs':{'file_name':'train_balanced.jsonl','formatting':'alpaca','columns':{'prompt':'instruction','query':'input','response':'output'}}}))
tok=AutoTokenizer.from_pretrained(R/'models/gemma-3-4b-it')
lengths=[]
for i,row in enumerate(rows):
 ids=tok.apply_chat_template([{'role':'user','content':prompt(row)},{'role':'assistant','content':row['output']}],tokenize=True)
 assert len(ids)+1024<32768,(row['id'],len(ids))
 lengths.append(len(ids))
(D/'length_audit.json').write_text(json.dumps({'n':len(rows),'maximum':max(lengths),'total_tokens':sum(lengths),'truncated':0}))
print('DATA_READY',len(selected),'max_length',max(lengths),flush=True)
