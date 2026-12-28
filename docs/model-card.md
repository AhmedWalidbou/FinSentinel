[Back to the README](../README.md)

# Model card: finsentinel-camembert

Published at [`Walid692/finsentinel-camembert`](https://huggingface.co/Walid692/finsentinel-camembert).

## Model

`camembert-base` fine-tuned for three classes: bearish (0), bullish (1), neutral (2). Three epochs, tracked with MLflow. The training script is `src/training/train.py`.

## Data

| Source | Language | Samples |
|---|---|---|
| Twitter Financial News | English | 11,713 |
| FiQA 2018 | English | 1,103 |
| **Total** | | **12,816** |

Split 80/10/10, stratified by label: 10,252 for training, 1,282 for validation, 1,282 for testing.

## Metrics

| Metric | Value |
|---|---|
| Accuracy | 0.7808 |
| F1 (weighted) | 0.7759 |

These come from `src/training/evaluate.py` on the test split, which is also in English. The F1 is weighted by class size, so it favours the majority class.

## Known issues

**Language mismatch.** CamemBERT is a French model, but all the labelled data is in English. No French score has been measured. The metrics above should not be read as performance on French text.

**Inconsistent labels.** The two sources do not number their classes the same way, and the loader keeps both conventions:

| FiQA label | Stored as | Meaning in this model | Samples |
|---|---|---|---|
| negative | 0 | bearish | 342 |
| neutral | 1 | **bullish** | 84 |
| positive | 2 | **neutral** | 677 |

So 761 samples, about 6% of the data, carry the wrong class. The same error affects the test split, and therefore the metrics.

**Class imbalance.** About 64% of the samples are stored as neutral.

**Observed effect.** On the French sentences used to validate the monitoring, the model never predicted bearish.

## Planned corrections

1. Map FiQA positive to bullish and neutral to neutral, then retrain.
2. Either use a multilingual or English base model, or collect labelled French data.
3. Report recall per class next to the global metrics.

## Intended use

A demonstration of model serving and monitoring. It should not inform investment decisions.
