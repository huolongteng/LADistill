"""Evaluate each completed checkpoint on the entire fixed test set."""
import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from peft import PeftModel
from rouge_score import rouge_scorer
import sacrebleu
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

STUDENT = "Qwen/Qwen3-0.6B"
TEACHER = "Qwen/Qwen3-8B"


@lru_cache(maxsize=50000)
def variable_indices(content, template):
    parts = re.split(r"(<\*>|\s+)", template.strip())
    pattern = "".join("(.*?)" if part == "<*>" else r"\s+" if part.isspace()
                      else re.escape(part) for part in parts)
    match = re.fullmatch(pattern, content)
    if match is None:
        return None
    spans = [match.span(i) for i in range(1,len(match.groups())+1)]
    return {i for i,word in enumerate(re.finditer(r"\S+",content))
            if any(word.start()<end and start<word.end() for start,end in spans)}


def parsing_metrics(rows):
    true = Counter(row["reference"] for row in rows)
    pred = Counter(row["prediction"] for row in rows)
    joint = Counter((row["reference"],row["prediction"]) for row in rows)
    combinations = lambda counts: sum(math.comb(count,2) for count in counts.values())
    a,b,tp = combinations(true),combinations(pred),combinations(joint)
    all_pairs = math.comb(len(rows),2)
    token_tp=token_fp=token_fn=aligned=0
    for row in rows:
        reference = variable_indices(row["input"], row["reference"])
        prediction = variable_indices(row["input"], row["prediction"])
        if reference is not None and prediction is not None:
            aligned += 1
            token_tp += len(reference & prediction)
            token_fp += len(prediction-reference)
            token_fn += len(reference-prediction)
    denominator=2*token_tp+token_fp+token_fn
    return {"n":len(rows), "ri":1-(a+b-2*tp)/all_pairs if all_pairs else 1,
            "pair_f1":2*tp/(a+b) if a+b else 1,
            "template_exact":sum(row["reference"]==row["prediction"] for row in rows)/len(rows),
            "variable_token_f1_on_aligned":2*token_tp/denominator if denominator else None,
            "token_alignment_coverage":aligned/len(rows)}


def anomaly_metrics(rows):
    counts=Counter()
    for row in rows:
        label=row["prediction"].strip().lower().rstrip(".")
        true=row["reference"]
        counts["invalid"] += label not in ("normal","abnormal")
        counts["correct"] += label==true
        counts["tp"] += label=="abnormal" and true=="abnormal"
        counts["fp"] += label=="abnormal" and true=="normal"
        counts["fn"] += label!="abnormal" and true=="abnormal"
        counts["tn"] += label=="normal" and true=="normal"
    tp,fp,fn=counts["tp"],counts["fp"],counts["fn"]
    return {"n":len(rows),**dict(counts),"accuracy":counts["correct"]/len(rows),
            "precision":tp/(tp+fp) if tp+fp else 0,
            "recall":tp/(tp+fn) if tp+fn else 0,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}


def summarize(rows):
    result={}
    for task in ("log_parsing","anomaly_detection"):
        domains=defaultdict(list)
        for row in rows:
            if row["task"]==task:
                domains[row["domain"]].append(row)
        metric=parsing_metrics if task=="log_parsing" else anomaly_metrics
        result[task]={domain:metric(items) for domain,items in sorted(domains.items())}
        if task=="anomaly_detection":
            result[task]["overall"]=anomaly_metrics([row for items in domains.values() for row in items])
    irs=[row for row in rows if row["task"] not in ("log_parsing","anomaly_detection")]
    scorer=rouge_scorer.RougeScorer(["rougeL"],use_stemmer=True)
    result["irs"]={"n":len(irs),
                   "rougeL":sum(scorer.score(row["reference"],row["prediction"])["rougeL"].fmeasure
                                for row in irs)/len(irs),
                   "bleu":sacrebleu.corpus_bleu([row["prediction"] for row in irs],
                                               [[row["reference"] for row in irs]]).score,
                   "note":"Lexical overlap with reference answers; not a factual correctness assessment."}
    result["generation"]={"n":len(rows),"truncated_prompts":sum(row["prompt_truncated"] for row in rows),
                           "output_limit_reached":sum(row["output_limit_reached"] for row in rows)}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("teacher_lora","student_kd","student_sft"),required=True)
    parser.add_argument("--root",type=Path,default=Path("/workspace/ijsmmc"))
    parser.add_argument("--batch-size",type=int,default=4)
    args=parser.parse_args()
    root=args.root
    output=root/"evaluations"/args.stage
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=root/"runs"/args.stage/"final"
    if not (root/"runs"/args.stage/"complete.json").exists():
        raise RuntimeError("Training stage is incomplete")
    fingerprint={file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                 for file in checkpoint.glob("*.safetensors")}
    source=root/"data/test.jsonl"
    identity={"stage":args.stage,"weights":fingerprint,
              "test_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
              "max_input_tokens":16384,"generation_limits":{"log_parsing":128,"anomaly_detection":8,"irs":512},
              "do_sample":False,"thinking":False}
    identity_path=output/"configuration.json"
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
        raise RuntimeError("Checkpoint/config changed; preserve the existing evaluation before restarting")
    identity_path.write_text(json.dumps(identity,indent=2)+"\n")
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,padding_side="left")
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.truncation_side="left"
    if args.stage=="teacher_lora":
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                                bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
        model=AutoModelForCausalLM.from_pretrained(TEACHER,torch_dtype=torch.bfloat16,
                                                  quantization_config=quant,device_map={"":0},
                                                  attn_implementation="sdpa")
        model=PeftModel.from_pretrained(model,checkpoint)
    else:
        model=AutoModelForCausalLM.from_pretrained(checkpoint,torch_dtype=torch.bfloat16,
                                                  device_map={"":0},attn_implementation="sdpa")
    model.eval()
    model.config.use_cache=True
    existing={}
    prediction_path=output/"predictions.jsonl"
    if prediction_path.exists():
        # A partially written final record is discarded before a resumable evaluation.
        for line in prediction_path.read_text().splitlines():
            try:
                row=json.loads(line)
                existing[row["id"]]=row
            except json.JSONDecodeError:
                pass
        with prediction_path.open("w") as handle:
            for row in existing.values():
                handle.write(json.dumps(row,ensure_ascii=False)+"\n")
    tests=[json.loads(line) for line in source.open()]
    remaining=[row for row in tests if row["id"] not in existing]
    remaining.sort(key=lambda row:(row["task"],len(row["input"])))
    started=time.monotonic()

    def generate(batch,limit):
        texts=[tokenizer.apply_chat_template(
            [{"role":"user","content":row["instruction"]+"\n\n"+row["input"]}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False) for row in batch]
        full_lengths=[len(tokenizer.encode(text,add_special_tokens=False)) for text in texts]
        encoded=tokenizer(texts,padding=True,truncation=True,max_length=16384,
                          add_special_tokens=False,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated=model.generate(**encoded,max_new_tokens=limit,do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
        answer_ids=generated[:,encoded["input_ids"].shape[1]:]
        predictions=tokenizer.batch_decode(answer_ids,skip_special_tokens=True)
        records=[]
        for row,prediction,tokens,length in zip(batch,predictions,answer_ids,full_lengths):
            ended=bool((tokens==tokenizer.eos_token_id).any().item())
            records.append({"id":row["id"],"task":row["task"],"domain":row["domain"],
                            "input":row["input"],"reference":row["output"],"prediction":prediction.strip(),
                            "prompt_tokens":length,"prompt_truncated":length>16384,
                            "output_limit_reached":len(tokens)>=limit and not ended})
        return records

    with prediction_path.open("a",buffering=1) as handle:
        index=0
        while index<len(remaining):
            first=remaining[index]
            task=first["task"] if first["task"] in ("log_parsing","anomaly_detection") else "irs"
            limit=identity["generation_limits"][task]
            batch=[]
            for row in remaining[index:index+args.batch_size]:
                row_task=row["task"] if row["task"] in ("log_parsing","anomaly_detection") else "irs"
                if row_task!=task:
                    break
                batch.append(row)
            try:
                records=generate(batch,limit)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch)==1:
                    raise
                records=[]
                for row in batch:
                    records.extend(generate([row],limit))
            for row in records:
                handle.write(json.dumps(row,ensure_ascii=False)+"\n")
                existing[row["id"]]=row
            index+=len(batch)
            if index%100<len(batch):
                print("EVAL_PROGRESS",args.stage,len(existing),"/",len(tests),
                      "seconds",round(time.monotonic()-started,1),flush=True)
    assert set(existing)=={row["id"] for row in tests}
    metrics=summarize(list(existing.values()))
    metrics["configuration"]=identity
    temporary=output/"metrics.tmp"
    temporary.write_text(json.dumps(metrics,indent=2)+"\n")
    temporary.replace(output/"metrics.json")
    (output/"complete.json").write_text(json.dumps({"evaluated":len(tests)})+"\n")
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=="__main__":
    main()
