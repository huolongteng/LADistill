"""Seven-domain frozen 200/1800 traditional parser benchmark and student comparison."""
import argparse,collections,importlib,json,math,os,random,re,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from run import ROOT,read_settings
from run_bgl_10_90 import predict
from run_bgl_traditional import load_parser,spell_predict,batch_predict,PARSERS,SETTINGS,ASSIGNMENT
from run_bgl_ft_tree import SOURCE,render_features
DOMAINS=['BGL','HDFS','Hadoop','HPC','Linux','Proxifier','Zookeeper'];METHODS=['Drain',*PARSERS,'FT-tree'];OUT=ROOT/'results/all_offline_200_1800'

def score(rows):
 ref=collections.Counter(rows.ref_event_id);pred=collections.Counter(rows.pred_event_id);joint=collections.Counter(zip(rows.ref_event_id,rows.pred_event_id));pairs=lambda c:sum(math.comb(n,2) for n in c.values())
 a,b,tp=pairs(ref),pairs(pred),pairs(joint)
 return {'n':len(rows),'ri':1-(a+b-2*tp)/math.comb(len(rows),2),'pair_f1':2*tp/(a+b) if a+b else 1,'template_exact':float((rows.pred_template==rows.ref_template).mean()),'matched':int(rows.pred_template.ne('').sum()),'reference_templates':len(ref),'predicted_clusters':len(pred)}

def ft_predict(reference,test,out):
 train=out/'train_content_200.log';train.write_text('\n'.join(reference.Content.iloc[:200])+'\n');middle=out/'features_by_template.txt';frequencies=out/'feature_frequency_order.txt'
 subprocess.run([sys.executable,'-W','ignore::SyntaxWarning',str(SOURCE/'main_train.py'),'-train_log_path',str(train),'-out_seq_path',str(out/'train_template_ids.txt'),'-templates',str(out/'train_ordered_features.txt'),'-fre_word_path',str(frequencies),'-middle_templates',str(middle),'-short_threshold','1','-match_model','1'],cwd=out,env={**os.environ,'PYTHONHASHSEED':'0'},check=True)
 sys.path.insert(0,str(SOURCE));ft=importlib.import_module('matchTemplate');matcher=ft.Match({'template_path':str(middle),'fre_word_path':str(frequencies),'match_model':1,'CUTTING_PERCENT':.3,'NO_CUTTING':1,'leaf_num':5});learned=dict(matcher.tag_template_dir);frequency=tuple(matcher.words_frequency);results=[]
 for row in test.itertuples(index=False):
  event,features=matcher.match(row.content,match_model=1)
  results.append((f'FT{event}',render_features(row.content,set(features.split()))) if event else (f'unmatched_{row.LineId}',''))
 assert learned==matcher.tag_template_dir and frequency==tuple(matcher.words_frequency)
 return pd.DataFrame(learned.items(),columns=['EventId','Features']),results

def normalized_batch_predict(parser,name,head,out,test):
 # These upstream parsers erase regex parameters before learning. Match in
 # that same representation, then restore punctuation and variable spans.
 parser.parse(head.name)
 templates=pd.read_csv(out/f'{head.name}_templates.csv',dtype=str,keep_default_na=False)
 candidates=[x for x in templates.itertuples(index=False) if x.EventTemplate.strip()]
 candidates.sort(key=lambda x:(-len(x.EventTemplate.replace('<*>','').split()),-int(x.Occurrences),x.EventId))
 patterns=[(x,re.compile('^'+' '.join('(.*?)' if token=='<*>' else re.escape(token) for token in x.EventTemplate.split())+'$')) for x in candidates]
 predictions=[]
 for row in test.itertuples(index=False):
  text=row.content;mapping=list(range(len(text)));erased=[]
  for regex in parser.para.rex:
   matches=list(re.finditer(regex,text))
   for match in reversed(matches):
    a,b=match.span()
    if a==b:continue
    erased.append((mapping[a],mapping[b-1]+1));text=text[:a]+text[b:];mapping=mapping[:a]+mapping[b:]
  pieces=list(re.finditer(r'[^\s=:,]+' if name=='IPLoM' else r'\S+',text));chars=[];offsets=[]
  for piece in pieces:
   if chars:chars.append(' ');offsets.append(None)
   a,b=piece.span();chars.extend(text[a:b]);offsets.extend(mapping[a:b])
  normalized=''.join(chars);chosen=None
  for template,pattern in patterns:
   match=pattern.fullmatch(normalized)
   if match is not None:chosen=(template,match);break
  if chosen is None:predictions.append((f'unmatched_{row.LineId}',''));continue
  template,match=chosen;spans=list(erased)
  for a,b in (match.span(i) for i in range(1,len(match.groups())+1)):
   mapped=[x for x in offsets[a:b] if x is not None]
   if mapped:spans.append((min(mapped),max(mapped)+1))
  merged=[]
  for a,b in sorted(spans):
   if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
   else:merged.append((a,b))
  rendered=row.content
  for a,b in reversed(merged):rendered=rendered[:a]+'<*>'+rendered[b:]
  predictions.append((template.EventId,rendered))
 return templates,predictions

def job(domain,method):
 out=OUT/domain/method;out.mkdir(parents=True,exist_ok=True)
 reference=pd.read_csv(ROOT/f'upstream/data/loghub_2k/{domain}/{domain}_2k.log_structured.csv',keep_default_na=False)
 assert reference.LineId.tolist()==list(range(1,2001))
 source=ROOT.parent/'log_dataset/data';canonical={split:[json.loads(s) for s in (source/f'{split}.jsonl').open()] for split in ['train','test']}
 for split,subset in [('train',reference.iloc[:200]),('test',reference.iloc[200:])]:
  expected=collections.Counter((r['input'],r['output']) for r in canonical[split] if r['task']=='log_parsing' and r['domain']==domain)
  actual=collections.Counter(zip(subset.Content,subset.EventTemplate));assert expected==actual,(domain,split,'Canonical dataset mismatch')
 test=reference.iloc[200:][['LineId','Content','EventId','EventTemplate']].rename(columns={'Content':'content','EventId':'ref_event_id','EventTemplate':'ref_template'}).reset_index(drop=True)
 raw=ROOT/f'upstream/data/loghub_2k/{domain}/{domain}_2k.log';lines=raw.read_bytes().splitlines(keepends=True);assert len(lines)==2000
 head=out/f'{domain}_train_200.log';head.write_bytes(b''.join(lines[:200]));random.seed(0);np.random.seed(0);start=time.monotonic()
 if method=='Drain':
  module=load_parser('Drain');config=read_settings(ROOT/'upstream/logparser/Drain/benchmark.py')[domain];templates=None;predictions=predict(module,config,reference.Content,False)
 elif method=='FT-tree':templates,predictions=ft_predict(reference,test,out)
 else:
  module=load_parser(method);config=read_settings(ROOT/f'upstream/logparser/{method}/benchmark.py')[domain];settings={k:config[k] for k in SETTINGS[method]};settings['outdir']=str(out)+('/' if method=='LKE' else '')
  regex=load_parser('Drain').LogParser.generate_logformat_regex
  if method=='MoLFI':module.logloader.LogLoader._generate_logformat_regex=regex
  else:module.LogParser.generate_logformat_regex=regex
  parser=module.LogParser(log_format=config['log_format'],rex=config['regex'],indir=str(out),**settings)
  if method=='Spell':templates,predictions=spell_predict(module,parser,head,test)
  elif method in ('IPLoM','LogSig','LKE'):templates,predictions=normalized_batch_predict(parser,method,head,out,test)
  else:templates,predictions=batch_predict(parser,method,head,out,test)
 test[['pred_event_id','pred_template']]=pd.DataFrame(predictions);result={'domain':domain,'method':method,'status':'complete',**score(test),'runtime_seconds':time.monotonic()-start,'train_n':200,'test_n':1800,'templates_updated_on_test':False,'assignment':('fixed templates matched in upstream training-normalized representation; restored to raw spans' if method in ('IPLoM','LogSig','LKE') else ASSIGNMENT.get(method,'native read-only match')),'training_data_verified':True,'test_data_verified':True}
 if templates is not None:templates.to_csv(out/'training_templates.csv',index=False)
 test.to_csv(out/'aligned_predictions.csv',index=False);(out/'metrics.json').write_text(json.dumps(result,indent=2));print('RESULT',json.dumps(result),flush=True)

def aggregate():
 results=[json.loads(p.read_text()) for p in OUT.glob('*/*/metrics.json')];pd.DataFrame(results).to_csv(OUT/'traditional_results.csv',index=False)
 student=json.loads((ROOT.parent/'log_dataset/gold_qwen35_4b_to_qwen3_06b/evaluations/student_kd/metrics.json').read_text())
 combined=results+[{'domain':d,'method':'Qwen3-0.6B KD','status':'complete',**student['log_parsing'][d]} for d in DOMAINS];df=pd.DataFrame(combined);df.to_csv(OUT/'comparison.csv',index=False)
 macro=[]
 for name in [*METHODS,'Qwen3-0.6B KD']:
  values=df[(df.method==name)&(df.status=='complete')];macro.append({'method':name,'completed_domains':len(values),**{k:float(values[k].mean()) for k in ['ri','pair_f1','template_exact']}})
 pd.DataFrame(macro).to_csv(OUT/'macro.csv',index=False)
 (OUT/'status.json').write_text(json.dumps({'status':'complete' if len(results)==len(DOMAINS)*len(METHODS) and all(x['status']=='complete' for x in results) else 'incomplete','completed_jobs':len(results),'total_jobs':49},indent=2))
 print(pd.DataFrame(macro).to_string(index=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('--domain');p.add_argument('--method');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if args.domain:
  try:job(args.domain,args.method)
  except Exception as e:
   out=OUT/args.domain/args.method;out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps({'domain':args.domain,'method':args.method,'status':'failed','error':str(e)}));raise
  return
 for domain in DOMAINS:
  for method in METHODS:
   out=OUT/domain/method;out.mkdir(parents=True,exist_ok=True)
   if (out/'metrics.json').exists() and json.loads((out/'metrics.json').read_text())['status']=='complete':continue
   print('RUN',domain,method,flush=True)
   try:
    with (out/'run.log').open('w') as f:subprocess.run([sys.executable,'-u',__file__,'--domain',domain,'--method',method],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
   except Exception as e:
    if not (out/'metrics.json').exists():(out/'metrics.json').write_text(json.dumps({'domain':domain,'method':method,'status':'failed','error':str(e)}))
    print('FAILED',domain,method,str(e),flush=True)
 aggregate()
if __name__=='__main__':main()
