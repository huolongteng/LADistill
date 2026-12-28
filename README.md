# LADistill

Project code for a unified small language model for log parsing, anomaly detection,
and log interpretation, root-cause analysis, and solution recommendation (IRS).

## Model

- Student repository: [GreatGoose/LADistill-270M](https://huggingface.co/GreatGoose/LADistill-270M).
- **The Hugging Face repository is currently a placeholder. Model weights have not been uploaded.**
- Student initialization: [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it).
- The final student uses full-parameter training, not a LoRA adapter.
- Teacher initialization: [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it),
  revision `093f9f388b31de276ce2de164bdc2081324b9767`, with a separately trained log-task LoRA.
- Final distillation configuration: OKD adaptation, feedback alpha 0.3, temperature 2,
  three epochs, student learning rate 2e-5, online-teacher learning rate 1e-5,
  effective batch size 8. See `log_dataset/gemma3_okd_alpha_03/method.json`.

The OKD application uses teacher-to-student KL for the student, and a weighted
student-to-teacher KL plus reference-answer cross-entropy for the online teacher.
The OKD method is credited to its original authors:
[Exploring and Enhancing the Transfer of Distribution in Knowledge Distillation for Autoregressive Language Models](https://arxiv.org/abs/2409.12512).
Our implementation applies this existing method to the log tasks; it is not the authors' code.

## Contents

Only project-authored scripts and essential configurations are included:

| Directory | Contents |
| --- | --- |
| `log_dataset/gemma3_okd_alpha_03/` | Final student configuration, OKD loss, training extension, student/teacher evaluation |
| `log_dataset/gemma3_h100_teacher/results/` | Teacher preparation/training/evaluation scripts and configurations; `results` is an inherited directory name, not an included result corpus |
| `log_dataset/gemma3_pure_kd_llamafactory/scripts/prepare.py` | Shared data preparation used by the final student; inherited directory name |
| `log_dataset/training/` | Local/API evaluation, metrics, and report-building code |
| `log_dataset/rq1_final/` | Post-hoc IRS task annotation and scoring code |
| `log_dataset/rq3_efficiency/scripts/` | CPU/GPU efficiency measurement scripts |
| `log_dataset/*.py` | Data collection, preparation, split freezing and verification |
| `drain_benchmark/` | Our wrappers for traditional parsing baselines |
| `scripts/score_predictions.py` | Score supplied prediction JSONL files |

Datasets, source-index records, predictions, scores, training logs, model weights,
optimizer states, checkpoints, environments and third-party source trees are excluded.
LLaMA-Factory is an unmodified external dependency and is not vendored.

## Data

Dataset download links are intentionally left blank for this release.

| Task/source | Train | Test | Download link |
| --- | ---: | ---: | --- |
| Log parsing: BGL, HDFS, HPC, Hadoop, Linux, Proxifier, Zookeeper | 1,400 | 12,600 | |
| Anomaly detection: BGL and HDFS | 12,000 | 3,000 | |
| IRS: LogLM, accepted Stack Overflow answers and Microsoft Q&A | 2,117 | 907 | |
| Total | 15,517 | 16,507 | |

Expected frozen files: `log_dataset/data/train.jsonl` and `log_dataset/data/test.jsonl`.
Each line is a JSON object containing `id`, `task`, `domain`, `instruction`, `input`,
and `output`. The `output` field is the reference response, not a model prediction.
Parsing uses one log entry per example; anomaly detection uses a log sequence.
IRS records may use `irs` or the original specific task labels.
The final protocol has no independent validation set.

Raw-input locations expected by the preparation scripts:

- Parsing: `drain_benchmark/upstream/data/loghub_2k/<domain>/`.
- Anomaly detection: `log_dataset/sources/BGL.zip` and `HDFS_v1.zip`.
- Original IRS: `log_dataset/sources/LogLM/`.

Generated files and downloaded data should stay outside version control.
The exact frozen splits and teacher sampling manifest are not included here.
Recollecting external sources may produce different data; matching the recorded
experiment requires the corresponding frozen data and sampling manifest.

## Environment

The recorded training stack used PyTorch 2.8.0, Transformers 4.57.6, PEFT 0.18.1,
TRL 0.24.0, Accelerate 1.11.0, datasets 4.0.0 and LLaMA-Factory commit `b4e4d3f`.
Teacher training additionally used FlashAttention 2.8.3 and Liger 0.6.4.
Install a PyTorch build appropriate for your CUDA environment before other dependencies.

```bash
python -m pip install -r requirements-eval.txt
# Training additionally requires the external LLaMA-Factory checkout/dependencies.
git clone https://github.com/hiyouga/LLaMA-Factory.git /path/to/LLaMA-Factory
git -C /path/to/LLaMA-Factory checkout b4e4d3f
python -m pip install -e /path/to/LLaMA-Factory
```

`requirements-eval.txt` specifies the core evaluation packages, not a complete
training environment lockfile. Traditional baseline dependencies are separate.
The original training hardware was one NVIDIA H100 80 GB. Efficiency scripts
were used with an RTX 3090 24 GB and Ryzen 5 3600X (four CPU compute threads).

## Evaluation

Once full model weights and the test data are available:

```bash
python log_dataset/gemma3_okd_alpha_03/scripts/evaluate_student.py \
  --model GreatGoose/LADistill-270M \
  --test-file log_dataset/data/test.jsonl \
  --output-dir outputs/student
```

`--model` also accepts a local full-checkpoint directory. This evaluator uses CUDA,
BF16, greedy generation, and adaptive batches. Output limits are 128 tokens for
parsing, 8 for anomaly detection, and 1,024 for IRS; prompts are not truncated.
The published path arguments are packaging adaptations of the original evaluator.
It cannot download model weights until they are added to the HF placeholder.

Score an existing prediction file without generating new responses:

```bash
python scripts/score_predictions.py --predictions outputs/student/predictions.jsonl \
  --output outputs/student/task_metrics.json
```

Predictions need `id`, `task`, `domain`, `input`, `reference`, and `prediction`.
Metrics: per-domain parsing Rand index and pairwise F1; per-domain anomaly
precision/recall/F1 (positive label `abnormal`); IRS BLEU and mean ROUGE-1/2/L F1.
BLEU uses the 0–100 scale; other scores use 0–1. IRS is grouped by the labels
provided in the input. Reproducing the final post-hoc IRS grouping requires its
separate task annotations; the scorer does not infer those annotations.

## Training code

Run from the repository root. The original layout expects:

- `log_dataset/models/gemma-3-270m-it/`: base student.
- `log_dataset/models/gemma-3-4b-it/`: base teacher.
- `log_dataset/models/gemma-3-4b-it-log-teacher-lora/`: trained teacher adapter/tokenizer.
- `log_dataset/gemma3_okd_alpha_03/data/` and `tokenized/`: prepared student inputs.

```bash
python log_dataset/gemma3_okd_alpha_03/scripts/train.py \
  log_dataset/gemma3_okd_alpha_03/train_config.json
```

These are the final method's research scripts. Some ancillary scripts expect
locally prepared caches, sampling manifests, model directories, or existing
prediction corpora. They are not a one-command reconstruction of the complete
experiment. The API-based evaluators and data-screening utilities require
`OPENROUTER_API_KEY` and may incur provider charges when explicitly run.
No API requests, training or full model evaluation were performed for this publication.
This release was checked for Python syntax and tested on synthetic metric inputs.
End-to-end execution remains unverified in the publication environment.

## LLaMA-Factory acknowledgement and citation

Training uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) as an
external dependency. The project-specific trainer and loss extensions are included
here; LLaMA-Factory itself was not modified or copied into this repository.

```bibtex
@inproceedings{zheng2024llamafactory,
  title={LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models},
  author={Yaowei Zheng and Richong Zhang and Junhao Zhang and Yanhan Ye and Zheyan Luo and Zhangchi Feng and Yongqiang Ma},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)},
  address={Bangkok, Thailand},
  publisher={Association for Computational Linguistics},
  year={2024},
  url={https://arxiv.org/abs/2403.13372}
}
```

Third-party libraries, baseline implementations, datasets and base models retain
their respective terms. This code publication does not change the Gemma model terms.
