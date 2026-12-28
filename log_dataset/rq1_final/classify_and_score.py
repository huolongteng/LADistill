import json,os,time,re,hashlib,concurrent.futures as cf,threading,csv
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
R=Path(__file__).resolve().parents[1];O=R/'rq1_final';LOCK=threading.Lock()
LABELS=['log_interpretation','root_cause_analysis','solution_recommendation']
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
def csvwrite(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 allrows=[]
 for split in ['train','test']:
  for l in (R/'data'/f'{split}.jsonl').open():
   r=json.loads(l)
   if r['task']=='irs':allrows.append((split,r))
 path=O/'irs_classification.jsonl';done={}
 if path.exists():
  for l in path.open():
   x=json.loads(l);done[x['id']]=x
 pending=[(s,r) for s,r in allrows if r['id'] not in done]
 prompt='''Classify each existing log-related technical Q&A into exactly one primary task. log_interpretation: asks what a message/error/event means or how to understand its behavior. root_cause_analysis: primarily asks why it happened, diagnosis or underlying cause. solution_recommendation: primarily requests how to fix, resolve, configure, implement a workaround or what action to take. Classify by the question's primary intent; answer is supporting context, not a requirement that all three components exist. For mixed intents choose the main practical request. Do not force balanced counts. Return a JSON object {"items":[{"id":"...","task":"one label","reason":"brief English explanation of the specific question intent, not a generic reason"}]} with one result per supplied item and no other text.'''
 def batch(items):
  entries=[{'id':r['id'],'question':r['input'][:16000],'accepted_answer':r['output'][:8000]} for _,r in items]
  payload={'model':'openai/gpt-6-luna','messages':[{'role':'system','content':prompt},{'role':'user','content':json.dumps(entries,ensure_ascii=False)}],'temperature':0,'max_tokens':2048,'response_format':{'type':'json_object'},'reasoning':{'effort':'minimal'}}
  for attempt in range(4):
   try:
    req=Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY'],'Content-Type':'application/json'})
    with urlopen(req,timeout=180) as f:b=json.load(f)
    text=b['choices'][0]['message']['content'];text=re.sub(r'^```(?:json)?\s*|\s*```$','',text.strip());out=json.loads(text)['items']
    assert {x['id'] for x in out}=={r['id'] for _,r in items} and len(out)==len(items)
    assert all(x['task'] in LABELS and x.get('reason') for x in out)
    lookup={r['id']:(s,r) for s,r in items}
    with LOCK:
     with (O/'classification_api_usage.jsonl').open('a') as f:f.write(json.dumps({'ids':[x['id'] for x in out],'usage':b.get('usage',{}),'response_id':b.get('id')})+'\n')
     for x in out:
      s,r=lookup[x['id']];x.update(split=s,original_task='irs',classifier=payload['model'],question_excerpted=len(r['input'])>16000,answer_excerpted=len(r['output'])>8000)
      with path.open('a') as f:f.write(json.dumps(x,ensure_ascii=False)+'\n')
      done[x['id']]=x
     write(O/'status.json',{'stage':'classifying','completed':len(done),'total':len(allrows)})
    return
   except HTTPError as e:
    if e.code in [401,402,403]:raise RuntimeError('Classification API HTTP '+str(e.code))
    if attempt==3:raise
   except Exception:
    if attempt==3:
     if len(items)>1:
      for item in items:batch([item])
      return
     raise
   time.sleep(2**attempt)
 with cf.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(batch,[pending[i:i+6] for i in range(0,len(pending),6)]))
 assert len(done)==len(allrows)
 # Separate task-indexed copies: preserve frozen original files and all prompts/answers.
 from collections import Counter
 counts={}
 for split in ['train','test']:
  c=Counter()
  with (O/f'{split}_task_indexed.jsonl').open('w') as f:
   for l in (R/'data'/f'{split}.jsonl').open():
    r=json.loads(l)
    if r['id'] in done:r={**r,'original_task':r['task'],'task':done[r['id']]['task'],'task_annotation':'AI-assisted primary-intent classification; original prompt and answer unchanged'}
    c[r['task']]+=1;f.write(json.dumps(r,ensure_ascii=False)+'\n')
  counts[split]=dict(c)
 write(O/'task_counts.json',counts);write(O/'classification_protocol.json',{'model':'openai/gpt-6-luna','prompt':prompt,'classes':LABELS,'question_max_characters':16000,'answer_max_characters':8000,'note':'Post-hoc task annotation only. No answer generation, no re-inference, no changes to frozen train/test files or splits.'})
 write(O/'status.json',{'stage':'scoring','classification_complete':len(done)})
 from rouge_score import rouge_scorer
 import sacrebleu
 scorer=rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True)
 sources=json.loads((R/'rq1_comparison.json').read_text());irsrows=[];adrows=[];parserows=[];detailed={}
 domains=['BGL','HDFS','HPC','Hadoop','Linux','Proxifier','Zookeeper']
 import csv as csvmod
 traditional=list(csvmod.DictReader((R.parent/'drain_benchmark/results/all_offline_200_1800/comparison.csv').open()))
 for method in ['Drain','Spell','IPLoM','LogSig','LKE','MoLFI','FT-tree']:
  a={x['domain']:x for x in traditional if x['method']==method};line={'Method':method}
  for d in domains:line[d]=f"{float(a[d]['ri'])*100:.2f}/{float(a[d]['pair_f1'])*100:.2f}"
  line['Macro average']=f"{sum(float(a[d]['ri']) for d in domains)/7*100:.2f}/{sum(float(a[d]['pair_f1']) for d in domains)/7*100:.2f}";parserows.append(line)
 for name,v in sources.items():
  d=v['details'];line={'Method':name}
  for domain in domains:
   x=d['log_parsing'][domain];line[domain]=f"{x['ri']*100:.2f}/{x['pair_f1']*100:.2f}"
  line['Macro average']=f"{v['parsing_RI']*100:.2f}/{v['parsing_F1']*100:.2f}";parserows.append(line)
  ad={'Method':name}
  for domain in ['BGL','HDFS']:
   x=d['anomaly_detection'][domain]
   for key in ['precision','recall','f1']:ad[f'{domain} {key}']=round(x[key]*100,4)
  adrows.append(ad)
  groups={t:[] for t in LABELS}
  for l in (R/v['source']).parent.joinpath('predictions.jsonl').open():
   x=json.loads(l)
   if x['task'] in ['log_parsing','anomaly_detection']:continue
   t=done[x['id']]['task'] if x['id'] in done else x['task'];groups[t].append(x)
  metrics={};line={'Method':name}
  for t,xs in groups.items():
   assert len(xs)==counts['test'][t]
   scores=[scorer.score(x['reference'],x['prediction']) for x in xs]
   m={'n':len(xs),'BLEU':sacrebleu.corpus_bleu([x['prediction'] for x in xs],[[x['reference'] for x in xs]]).score}
   for k in ['rouge1','rouge2','rougeL']:m[k]=sum(s[k].fmeasure for s in scores)/len(scores)*100
   metrics[t]=m
   for k in ['BLEU','rouge1','rouge2','rougeL']:line[f'{t} {k}']=round(m[k],4)
  irsrows.append(line);detailed[name]=metrics
 csvwrite(O/'RQ1_日志解析.csv',parserows);csvwrite(O/'RQ1_异常检测.csv',adrows);csvwrite(O/'RQ1_IRS.csv',irsrows);write(O/'irs_metrics_by_task.json',detailed)
 def mdtable(rows):
  ks=list(rows[0]);return '| '+' | '.join(ks)+' |\n| '+' | '.join(['---']*len(ks))+' |\n'+'\n'.join('| '+' | '.join(str(x[k]) for k in ks)+' |' for x in rows)
 md='# RQ1完整结果\n\n解析为RI/F1百分制；异常检测P/R/F1百分制。IRS为BLEU及ROUGE-1/2/L百分制，BLEU按每类完整语料计算。异常检测和IRS不设置整体列。\n\n## 日志解析\n\n'+mdtable(parserows)+'\n\n## 异常检测\n\n'+mdtable(adrows)+'\n\n## IRS\n\n'+mdtable(irsrows)+'\n\n任务样本量：\n\n'+json.dumps(counts,ensure_ascii=False,indent=2)+'\n\n新增IRS样本借助AI按原问题主要意图进行分类；原始I/R/S标注保持。使用已有预测重新分组评分，没有重新生成答案，也未改变原训练任务提示。此为现有实验数据的事后任务标注，不代表模型当时使用了分类后的提示训练或推理。冻结数据及历史结果均保留。Llama异常检测使用已记录的重跑配置。\n'
 (O/'RQ1_完整结果.md').write_text(md)
 write(O/'status.json',{'stage':'complete','classified':len(done),'counts':counts})
if __name__=='__main__':
 try:main()
 except Exception as e:write(O/'status.json',{'stage':'failed','error':str(e)});raise
