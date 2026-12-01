# TruthGuard claim-verification evaluation

Generated 2026-12-01 13:26:19. Validation pairs: 691, test pairs: 672.
Model selected on validation macro-F1: **MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli**.

Caveats: Only datasets with real evidence text are evaluated (VitaminC, SciFact; FEVER once the Wikipedia dump is added); LIAR is excluded. Each dataset's labels are relative to different things, so read the per-dataset rows, not just the pooled score. Models trained on FEVER or VitaminC are not held-out on those datasets. Pairs use gold evidence, so this measures the verifier alone, not retrieval.

## Validation (all candidate models)

| Model | Accuracy | Macro-F1 | Training data (unverified note) |
|---|---|---|---|
| cross-encoder/nli-deberta-v3-base | 55.9% | 56.1% | SNLI + MultiNLI. DeBERTa-v3. |
| cross-encoder/nli-roberta-base | 52.5% | 53.0% | SNLI + MultiNLI. RoBERTa. |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | 62.7% | 61.8% | MNLI + FEVER-NLI + ANLI. FEVER NUMBERS ARE CONTAMINATED. DeBERTa-v3. |

## Held-out test (selected model only)

#### MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
n=672  accuracy=63.4%  macro-F1=61.9%  macro-P=67.8%  macro-R=67.0%

| Verdict | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SUPPORTED | 92.3% | 57.8% | 71.1% | 353 |
| REFUTED | 83.3% | 66.2% | 73.8% | 219 |
| NOT_ENOUGH_INFO | 27.8% | 77.0% | 40.8% | 100 |

Confusion matrix (rows = true, columns = predicted: SUPPORTED, REFUTED, NOT_ENOUGH_INFO)

    [204, 13, 136]
    [10, 145, 64]
    [7, 16, 77]

| Dataset | n | Accuracy | Macro-F1 (labels present) |
|---|---|---|---|
| scifact | 172 | 42.4% | 44.7% |
| vitaminc | 500 | 70.6% | 66.9% |