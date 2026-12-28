import json
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[1];ds=load_from_disk(R/'tokenized')['train'];source=[json.loads(s) for s in (R/'data/train_balanced.jsonl').open()]
tok=AutoTokenizer.from_pretrained(R/'models/gemma-3-4b-it');assert len(ds)==len(source)==15517
supervised=0
for row,raw in zip(ds,source):
 labels=[x for x in row['labels'] if x!=-100]
 assert labels and 106 in labels
 assert tok.decode(labels,skip_special_tokens=True).strip()==raw['output'].strip()
 text=tok.decode(row['input_ids'],skip_special_tokens=False)
 assert raw['instruction'] in text
 assert len(row['input_ids'])<32768
 supervised+=len(labels)
result={'rows':len(ds),'complete_prompt_and_answer':True,'answer_only_loss':True,'supervised_tokens':supervised}
(R/'data/native_cache_audit.json').write_text(json.dumps(result,indent=2));print('NATIVE_CACHE_AUDIT',result,flush=True)
