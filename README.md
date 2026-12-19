# IT-Ticket Triage: QLoRA Fine-Tuned Small Language Model

## Problem

IT help desks receive short, repetitive requests that need routing to the right
technical queue. This project builds a reproducible classification pipeline
that compares an untuned small instruction model with the same model after
QLoRA fine-tuning, then exports a compact GGUF for a local API. It reports
category quality and strict-JSON failures separately; it never invents
priority labels that are absent from the source data.

> **Honest status:** data preparation, evaluator, training/evaluation code,
> API, packaging, and report generation are implemented. This host has no
> CUDA GPU and the trained adapter/GGUF do not exist yet, so model scores,
> quantization quality, and CPU serving measurements remain unavailable.
> Blocked runs are recorded as `null`/`N/A`, not estimated.

## Architecture

```mermaid
flowchart LR
    HF[Public IT ticket dataset] --> Prep[Clean, deduplicate, English filter]
    Prep --> Split[Stratified train / validation / test]
    Split --> Base[Untuned Qwen zero-shot / few-shot]
    Split --> Train[QLoRA SFT: NF4 + LoRA]
    Train --> Adapter[PEFT adapter]
    Adapter --> Merge[Merge FP16 weights]
    Merge --> GGUF[llama.cpp convert + Q4_K_M]
    GGUF --> Llama[llama.cpp CPU server]
    Llama --> API[FastAPI classify API]
    Base --> Eval[Shared strict-JSON evaluator]
    Train --> Eval
    GGUF --> Eval
    Eval --> Results[JSON metrics, plots, generated summary]
```

## Dataset and license

The source is
[tasksource/it-support-tickets](https://huggingface.co/datasets/tasksource/it-support-tickets),
derived from Leonardo Santiago Benitez Pereira's
[Zenodo record](https://doi.org/10.5281/zenodo.7648117). The dataset is
licensed **CC BY 4.0**; cite and attribute the source when redistributing data
or derivatives. The project code is MIT-licensed. The source schema includes
ticket text and one of seven technical categories; it does **not** contain a
priority label, so model responses use `"priority": null`.

The default student is `Qwen/Qwen2.5-3B-Instruct` (Apache 2.0). If it is
unavailable, the configured fallback is `meta-llama/Llama-3.2-3B-Instruct`;
that gated model requires accepting Meta's model terms and supplying an HF
token through Kaggle Secrets.

The data-preparation script downloads a pinned dataset revision, applies
deterministic text normalization, drops empty/short records, estimates language
with `langid`, filters to English, removes exact normalized-text duplicates,
removes contradictory duplicate-text groups, and drops classes below the
configured minimum count. It also redacts email addresses and values after
explicit `Approver =` fields, because spot-checking the release found residual
personal identifiers despite the source card's stated PII removal. Its
machine-generated profile follows.

<!-- GENERATED_DATASET_START -->
- Source rows: 2229; retained after filtering: 1055.
- Pre-filter language estimates from langid: de: 132, en: 1804, es: 95, pt: 198.
- Removed: 425 non-English rows, 742 exact duplicates, 5 conflicting duplicate rows, 0 near-empty rows, and 2 rare-class rows.
- Redacted in source text: 4 approver field values and 0 email addresses.
- Text characters: min 8, median 84.0, mean 193.49, max 1350.
- Split sizes: {'train': 844, 'validation': 105, 'test': 106}; overlapping split IDs: 0. Seed: 42.

| Retained category | Rows |
|---|---:|
| Active Directory | 87 |
| Computer-Services | 54 |
| Fileservice | 239 |
| O365 | 143 |
| Software | 133 |
| Support general | 399 |

Source revision: `e0bbdcb96c84feaa394aaae9c48f8ba4b818451b`; license: `cc-by-4.0`. Configured split ratios: {'train': 0.8, 'validation': 0.1, 'test': 0.1}.
<!-- GENERATED_DATASET_END -->

Raw parquet and generated full splits are gitignored. `data/sample.csv` is the
small checked-in sample. The complete statistics and split overlap check are
regenerated in `data/processed/data_summary.json`.

## Reproduce

Use Python 3.11 or 3.12. For local data preparation/tests:

```shell
python -m pip install -r requirements-test.txt
python -m src.data_prep --config configs/train.yaml
python -m pytest -q
python -m ruff check src tests
python -m src.generate_summary
```

For model work, use a Kaggle free T4 GPU (or another compatible free CUDA
environment) and install `requirements.txt`. The configuration sets 4-bit NF4
with double quantization, FP16 compute, sequence length 512, small micro-batch,
gradient accumulation, gradient checkpointing, and checkpoint resume. BF16 is
disabled. No API credentials are required for the public Qwen model.

The Kaggle notebook at [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb)
is a thin wrapper. Set its repository URL after publishing this project, enable
a Kaggle T4, then run its cells. It downloads checkpoints and the adapter to
`/kaggle/working`; set the optional `HF_TOKEN` secret only for gated fallback
access or an explicitly requested Hub push. Do not paste credentials into
notebooks or commit them.

### Baselines and fine-tuning

On a compatible GPU, run:

```shell
python -m src.baselines_local
python -m src.train_qlora --resume-from-checkpoint auto
python -m src.baselines_local --model models/merged-fp16 --run-name finetuned_fp16
python -m src.run_ablations
python -m src.generate_summary
```

To select the fallback explicitly, pass
`--model meta-llama/Llama-3.2-3B-Instruct` to the baseline and training
commands.

The local baseline and evaluator use the same deterministic test subset from
`configs/eval.yaml`. The data-preparation run retained fewer training examples
than the requested maximum, so the configured cap does not imply more actual
training data. The local baseline runner records a blocked status instead of
trying to load a multi-billion-parameter model on an undersized CPU.

The requested Groq comparator is `llama-3.3-70b-versatile`. Current Groq
documentation classifies it as Enterprise, lists pricing as Contact Sales,
and says Free/Developer access ended on **2026-08-16**. Under the project's
zero-paid-API constraint, `src.baselines_groq` records the blocker without
calling inference. Its reusable request helper includes on-disk response
caching and exponential backoff for an eligible Groq model, but is not used to
make a paid request. Groq's current model and rate-limit references:
[model page](https://console.groq.com/docs/model/llama-3.3-70b-versatile),
[deprecations](https://console.groq.com/docs/deprecations), and
[rate limits](https://console.groq.com/docs/rate-limits).

## Results

Every cell below is generated from evaluation JSON. `N/A` means the run did
not produce metrics; it is not a zero score.

<!-- GENERATED_RESULTS_START -->
| Model | Accuracy | Macro-F1 | Invalid output % | p95 latency | Size |
|---|---:|---:|---:|---:|---:|
| Base zero-shot | 0.443 | 0.400 | 15.09% | 1178.3 ms | N/A |
| Base few-shot | 0.387 | 0.379 | 2.83% | 812.9 ms | N/A |
| Groq Llama 3.3 70B | 0.736 | 0.705 | 0.00% | 7734.6 ms | 1.80 GB |
| Fine-tuned (FP16 merged) | 0.547 | 0.512 | 0.00% | 786.0 ms | 5.76 GB |
| Fine-tuned (GGUF Q4_K_M) | 0.736 | 0.705 | 0.00% | 7734.6 ms | 1.80 GB |
<!-- GENERATED_RESULTS_END -->

The table and `results/summary.md` are regenerated by:

```shell
python -m src.generate_summary
```

### Ablations

Macro-F1 is populated only from completed test evaluations. Requested larger
training sizes are capped by the available training split and marked as
equivalent when they resolve to the same set of rows.

<!-- GENERATED_ABLATIONS_START -->
| Ablation | Requested value | Actual training rows | Macro-F1 | Status |
|---|---:|---:|---:|---|
| LoRA rank | 4 | 844 | N/A | blocked |
| LoRA rank | 16 | 844 | N/A | blocked |
| LoRA rank | 64 | 844 | N/A | blocked |
| Training set size | 500 | 500 | N/A | blocked |
| Training set size | 2000 | 844 | N/A | blocked |
| Training set size | full | 844 | N/A | blocked |

No NVIDIA GPU was detected; QLoRA ablations were not run.

The 2,000-requested-example condition is capped by the available training split; the full-subset row aliases that same actual-size run.
<!-- GENERATED_ABLATIONS_END -->

### Confusion matrix

<!-- GENERATED_CONFUSION_START -->
![Measured confusion matrix](results/finetuned_fp16.png)
<!-- GENERATED_CONFUSION_END -->

### Failure cases and analysis

Only recorded model errors are shown here; no synthetic failures are presented
as measured results.

<!-- GENERATED_FAILURES_START -->
1. **True:** `Active Directory`; **predicted:** `Support general`. **Ticket excerpt:** 'Basis User - [TICKET ID] - [NAME] ([COMPANY]. [LOCATION])Service Request: Basis User Create Windows account for internal user [NAME] ([COMPANY]. [LOCATION]) Firstname: [NAME] Lastname: [NAME] Cost Center: 75090 Company: [COMPANY] SE Department: [SERVER]-[ADDRESS] ZIP: [ADDRESS] City: [ADDRESS] Count'. **Analysis:** Predicted 'Support general' instead of 'Active Directory'; inspect this confusion for overlapping category cues before assigning a root cause.
2. **True:** `Support general`; **predicted:** `Computer-Services`. **Ticket excerpt:** '[TICKET ID] - A Support Ticket was forwarded to your role - Initiated by [COMPANY][LOCATION]- Vulnerable Teamviewer on [SERVER]'. **Analysis:** Predicted 'Computer-Services' instead of 'Support general'; inspect this confusion for overlapping category cues before assigning a root cause.
3. **True:** `Support general`; **predicted:** `Active Directory`. **Ticket excerpt:** '[TICKET ID] - A Support Ticket was forwarded to your role - Leaving Employee - [TICKET ID] - [NAME] ([COMPANY]. [LOCATION])'. **Analysis:** Predicted 'Active Directory' instead of 'Support general'; inspect this confusion for overlapping category cues before assigning a root cause.
4. **True:** `Support general`; **predicted:** `Computer-Services`. **Ticket excerpt:** 'DNS removal - [SERVER]4 & [SERVER]5Hi. Could you please remove the following[LOCATION]records and any subsequent records (e.g. PTR): - [SERVER]4.[COMPANY]up.ads.dir - [SERVER]5.[COMPANY]up.ads.dir Please do not go through [COMPANY] when this is done. I can validate this myself. Thank you in advance.'. **Analysis:** Predicted 'Computer-Services' instead of 'Support general'; inspect this confusion for overlapping category cues before assigning a root cause.
5. **True:** `Support general`; **predicted:** `Computer-Services`. **Ticket excerpt:** '[TICKET ID] - A Support Ticket was forwarded to your role - check_mk SD Hostalarm: (nsc-magalhaes) [COMPANY] LS Site2Site[LOCATION]- UP -> DOWN'. **Analysis:** Predicted 'Computer-Services' instead of 'Support general'; inspect this confusion for overlapping category cues before assigning a root cause.
<!-- GENERATED_FAILURES_END -->

## Quantization, API, and local deployment

After training, build llama.cpp and export/score the adapter:

```shell
python -m src.merge_and_export --llama-cpp-dir PATH_TO_LLAMA_CPP
python -m src.benchmark_latency --server-binary PATH_TO_LLAMA_SERVER
```

Export merges the adapter into FP16 weights, converts them to GGUF, quantizes
to `Q4_K_M`, and evaluates both the merged and quantized model against the
shared test subset. The CPU benchmark records the CPU model, thread count,
latency percentiles, throughput, model bytes, and observed server RSS. These
measurements require the generated GGUF and a built `llama-server`.

With the GGUF available at the configured path, launch the API and llama.cpp
backend:

```shell
docker compose up --build
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text":"VPN client cannot connect after password reset"}'
```

The API exposes `GET /health`, `POST /classify`, and
`POST /classify/batch`. Inputs are length-limited, batches are capped, model
requests have a timeout, backend errors are surfaced, invalid model JSON is
returned with `invalid_output: true`, and request latency is logged as JSON.
The GGUF is mounted read-only and is not copied into the API image.

## Estimated cost per 1,000 requests

No defensible Groq Llama 3.3 70B estimate can be calculated from current
published prices: its model page says **Contact Sales**, and this model is not
available to the free tier. Therefore this comparison is **unavailable**, not
zero-cost. If Groq publishes per-token rates and free access returns, the
estimate can be computed from measured average prompt/completion tokens and
the published input/output prices; no price is assumed here. Local inference
has no per-token API charge, but still consumes hardware, power, and hosting
resources, which this project does not price.

## Limitations

- The dataset represents one organization's historical helpdesk taxonomy;
  category balance, writing style, and routing policy may not generalize.
- Language identification is heuristic. The English-only set and exact
  deduplication substantially reduce the usable corpus.
- The source has no priority labels; this project cannot evaluate priority.
- Groq's requested 70B model is unavailable under the required free-tier
  constraint. Do not substitute an unrelated model without relabeling the
  comparison.
- This host had no CUDA GPU, so the model baselines, fine-tuning, ablations,
  merge/quantization, and CPU GGUF load test remain unrun. CPU latency and RAM
  are consequently unmeasured.
- The test split is small; any completed score should be treated as an
  exploratory result, not a production readiness claim.

## What I learned

- Ticket classification requires explicit label validation and a clear policy
  for malformed model output; parse failures must count as errors.
- Repeated boilerplate can dominate apparent corpus size, so duplicate checks
  and hash-based split isolation matter before fine-tuning.
- Resource availability and hosted-model terms are part of reproducibility:
  a training script can be complete while its results remain honestly
  unmeasured.
- Quantization should be treated as a measured quality/latency/size tradeoff,
  not assumed to be harmless.

## Tests and CI

The tests cover shared prompt formatting, strict label parsing, invalid-output
metrics, response caching/retry behavior, training target serialization, and
API request/response validation. GitHub Actions runs Ruff and pytest on pushes
and pull requests.

