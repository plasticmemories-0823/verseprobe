# VerseProbe

**Multilingual authorship detection · AIGCTrustDetect at COLING 2027 · Task 1, Phase 2**

Team **infinity0823** · [Technical report](technical_report.pdf) · [Task and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules) · [CodaBench](https://www.codabench.org/competitions/18996/)

VerseProbe learns from triples of human, generated and refined texts about a common topic. At inference time it needs **one passage**. Two XLM-R readers examine different windows of that passage. A fixed weighted sum of their class scores and three training-derived offsets produce one decision.

| Goal | What you need | Start here |
| --- | --- | --- |
| Inspect the release and run the tests | Code and dependencies | [Setup](#setup) |
| Train the system independently | Public base model and official training data | [Train from source](#train-from-source) |
| Replay the original model | Public base model and the two authorized checkpoint files | [Original checkpoint audit](#original-checkpoint-audit) |

This repository contains source code, the report, model settings, checksums and aggregate training diagnostics. Keep datasets, vocabularies, neural weights, logits, predictions and archives in private storage. The public training route needs no team credentials. Access to the original training snapshots is separate.

## Setup

Run commands from the repository root in a fresh Python 3.12 environment. The reference run used Windows x86-64, Python 3.12.14 and PyTorch 2.8.0+cu128. CUDA inference and training use BF16 on GPU 0 and check its temperature through `nvidia-smi`. CPU runs use FP32.

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `. .venv/bin/activate` in a POSIX shell. For the reference CUDA build, install the following wheel first.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU use, substitute `https://download.pytorch.org/whl/cpu` for the wheel index above. Then install the remaining pinned dependencies and verify the release.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py verify
python -B -m unittest discover -s tests -v
mkdir private
```

The tests use generated inputs. They check label order, text-only scoring, window shapes, frozen layers, save/restore, calibration isolation, source and checkpoint metadata, and archive validation. They need neither a GPU nor competition data. Keep the original LF line endings, as the deployment checks file bytes.

### Obtain the public backbone

```sh
python -B reproduce.py fetch-base
```

This downloads only `config.json`, `tokenizer.json` and `model.safetensors` from the [pinned XLM-R Base revision](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) into `weights/base/`. [reader/windows.py](reader/windows.py) records all three expected SHA-256 values. With an existing snapshot, use `python -B reproduce.py fetch-base --from-dir private/base` to copy those files offline. Training and scoring use local files only.

### Obtain the official inputs

Use the unmodified UTF-8 files from the [organizers' downloads](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#downloads). The table gives the filenames used below and the SHA-256 values observed for this run. Rename the training file when saving it, or point `--source` to its original name.

| Official file | Local path | SHA-256 |
| --- | --- | --- |
| [train.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json) | `private/task1.json` | `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b` |
| [testp2.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json) | `private/testp2.json` | `755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139` |

Use Phase 2 data only for evaluation. Training rejects any input other than the pinned training release. Neither test phase contributes to training, calibration, grouping, sampling or adaptation.

## Train from source

Start with the official training file and the base model. The first command can be used alone to check the entire training split and tokenization before committing to a full run. The second command can also build this cache from scratch.

```sh
python -B reproduce.py train --source private/task1.json --prepare-only
python -B reproduce.py train --source private/task1.json --device cuda
```

The default work directory is `private/rebuild/`. Only a verified preparation cache is reusable. For another run, give both training and prediction a fresh common `--work` path. Use `--device cpu` on systems without a compatible GPU. Full CPU training can take considerable time.

1. [Split](study/split.py) keeps each original triple together. It joins groups sharing any NFC-normalized, whitespace-collapsed, case-folded text across classes. This normalization is for grouping only. The encoder reads the original text. The 19,200 triples yield 19,199 components.
2. [Tokenization](study/passage_cache.py) recreates the frozen partitions and checks the training-only cache against `cea51f27226b5a6f015c4bce692dce2b459ab6cd7c89014145fe9409ad73ff16`. Each reader fits on the same 15,564 triples. Another 830 triples serve for epoch selection and calibration. The remaining 2,806 form a historical comparison set.
3. [Training](study/fit_author.py) combines label cross-entropy for individual documents with a column-wise ranking loss within each triple. For every class, the latter predicts which of the three documents belongs to it. Each triple shares a randomly sampled viewing rule. The head concatenates the first token and the mean of non-padding tokens excluding start and end markers. The best epoch maximizes macro-F1 of a 60/40 ends/center blend on the 830 triples.
4. [Evaluation](study/window_eval.py) replays the deployed views on training-side passages and checks direct text inference against the cache. [Calibration](study/score_transfer.py) estimates a nonnegative blend and class offsets by regularized log loss. Five component-disjoint folds measure calibration on the 830 triples. The final calibrator uses all 830. The historical comparison then uses those coefficients unchanged.

| Token budget | Seed | Epochs | Selected in the original run | Frozen blocks | Top encoder LR | Ranking weight | Label smoothing |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 288 | 137 | 3 | 2 | 2 | 0.000024 | 0.24 | 0.018 |
| 384 | 551 | 2 | 1 | 3 | 0.000018 | 0.34 | 0.012 |

Both readers freeze the embeddings and take six triples per optimizer step. The driver reads the exact settings from the two checkpoint manifests. Independent runs select their own best epochs and recalibrate their own models. Floating-point arithmetic and backend choices can affect checkpoint bytes and individual labels.

After training, run the new pair on the official Phase 2 input.

```sh
python -B reproduce.py predict-retrained --source private/testp2.json --out private/retrained-p2 --device cuda
```

The new fusion is in `private/rebuild/dev-fusion/fusion.json`. The training-only confirmation is in `private/rebuild/blind-fusion/metrics.json`. The directory name `blind` is historical. These groups had been seen in earlier experiments on a different detector.

## Original checkpoint audit

This route requires the original trainable parameters. They are excluded from the public release. For an organizer-requested audit, use an agreed restricted transfer channel. A reviewer who has those two files can reproduce the original model without training. Preserve these paths under `private/authorized/`.

| Relative path | SHA-256 |
| --- | --- |
| `reader288/reader.safetensors` | `13eabf5d6dd2d9959e1cd70acdcfe4cf93a5bd7214bac61c981ce225cb4d35ed` |
| `reader384/reader.safetensors` | `47d628c0babb65d7c2ea693fd232890a5b827df8114e5f8bf22bc59a832659bd` |

```sh
python -B reproduce.py stage --weights private/authorized
python -B run.py --check
python -B run.py --phase 2 --source private/testp2.json --expected 755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139 --out private/p2-run --device cuda --limit 76
```

The check needs no evaluation file. It verifies the base assets, both partial checkpoints, training configuration, source hashes, fusion and confirmation. Use the reference CUDA environment for the closest replay. For a CPU check use `--device cpu` and omit `--limit 76`. Every prediction run needs a new output directory.

The release keeps the original entry point, verified inference engine and all 13 files pinned by the training-side fusion manifest byte-for-byte. Shared helpers are scoped to Task 1. The compatibility adapter in `verse/detector.py` supports the serializer's older import interface. The production command above always goes through `reader.verified`.

[run.py](run.py) calls [reader/verified.py](reader/verified.py). The [input stream](verse/predict.py) passes only one text string to the detector and preserves IDs solely for serialization. For each reader, three views contribute logits with weights 0.48 for ends, 0.27 for thirds and 0.25 for center. The center view first selects the middle 64% of the passage. The [frozen fusion](weights/fusion.json) combines reader logits with coefficients 0.7268768463 and 0.2731231537, adds the centered class offsets and takes the argmax. No other passage or batch statistic enters the decision.

## Outputs and Phase 2 packaging

The required output is `prediction.json` with 1,000 ID/label pairs. The labels are 0 for human, 1 for generated and 2 for human text refined by an LLM. Use `receipt.json` to check the row count, input, ordered IDs and prediction digest. `method.json` identifies the exact model and weights.

**The ZIP emitted by the inference engine contains predictions only.** For the Phase 2 archive, supply the public repository URL to the local packaging helper. If you fork this repository for another submission, update the URL. For a fresh training run, change `--run` to `private/retrained-p2`.

```sh
python -B build_submission.py --run private/p2-run --repository https://github.com/plasticmemories-0823/verseprobe --out private/submission.zip
```

The helper checks the run receipt, labels, ID order and uniqueness, then writes exactly `prediction.json`, the repository's `technical_report.pdf` and a single-line `github_url.txt` at the ZIP root. It makes no upload. Repository visibility and report review remain with the organizers.

## Training-side evidence

Macro-F1 below comes from the [historical comparison](weights/confirmation.json) of 8,418 labeled training passages. These numbers cannot establish a Phase 2 score or rank.

| Fixed system | Macro-F1 |
| --- | ---: |
| 288-token reader, uncalibrated | 0.948959 |
| 288-token reader, calibrated | 0.956252 |
| Two readers, learned blend and class offsets | **0.957071** |

The full method corrected 109 errors and introduced 41 relative to the uncalibrated reader. Its macro-F1 gain of 0.008112 had a paired 95% interval of [0.005276, 0.010966]. Compared with the calibrated 288-token reader alone, the gain was 0.000819 with an interval of [−0.000993, 0.002738]. Most of the measured gain came from calibration. The [bootstrap](study/paired_f1.py) resamples entire groups 2,048 times with fits held fixed. Its interval excludes uncertainty from retraining and future distribution shifts.

## Attribution and limits

The encoder uses [XLM-R Base](https://huggingface.co/FacebookAI/xlm-roberta-base) by Conneau et al. ([ACL 2020](https://aclanthology.org/2020.acl-main.747/)). The AIGCTrustDetect organizers supplied the task data and evaluation protocol. OpenAI Codex assisted with the code, experiments and report. The two local classifiers made the predictions. A detector can misclassify a human passage, especially after editing. Its label alone cannot establish misconduct.
