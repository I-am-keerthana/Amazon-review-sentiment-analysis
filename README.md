# Sentiment Analysis of Amazon Fine Food Reviews: VADER vs. RoBERTa

This project compares two sentiment analysis models on Amazon fine food reviews. VADER is a rule-based model from NLTK. RoBERTa is a pretrained transformer from Hugging Face (`cardiffnlp/twitter-roberta-base-sentiment-latest`). The project measures how often each model's predicted sentiment matches a reference label and analyzes where the models disagree.

## Data

- **Source:** Amazon Fine Food Reviews dataset (`Reviews.csv`), a public Kaggle dataset.
- **Sample:** A random sample of 50,000 reviews with `random_state=42`. Preliminary runs used 5,000 reviews.
- **Reference labels:** Derived from the star rating: 4–5 stars = positive, 3 stars = neutral, 1–2 stars = negative. Star ratings are a proxy for sentiment, not human-labeled ground truth. A 3-star review can be mixed, and some reviews contradict their star rating.

## Method

1. Draw a reproducible random sample of reviews.
2. Score each review with VADER and compute its compound score, mapped to positive, neutral, or negative using thresholds of ±0.05.
3. Score each review with RoBERTa, batching by length and saving checkpoints so the run can resume after an interruption.
4. Compare both models against the reference labels.
5. Export disagreements between the models for manual error tagging.

## Evaluation

| Criterion | Description |
|---|---|
| Overall accuracy | Share of reviews where the predicted label matches the reference label |
| Per-class precision, recall, F1 | Performance for negative, neutral, and positive separately |
| Confusion matrix | Shows which kinds of errors each model makes |
| Accuracy by review length | Short (≤20 words), medium (21–60), and long (>60) |
| Accuracy with and without negation | Reviews containing negation words such as "not," "no," "never," or "n't" |
| Manual error tagging | 200 disagreements tagged as label noise, negation, mixed sentiment, sarcasm, or other |

## Results

### Full run (50,000 reviews)

| Metric | VADER | RoBERTa |
|---|---|---|
| Overall accuracy | [TBD] | [TBD] |
| Negative F1 | [TBD] | [TBD] |
| Neutral F1 | [TBD] | [TBD] |
| Positive F1 | [TBD] | [TBD] |

Accuracy by length: [TBD]
Accuracy with and without negation: [TBD]
Manual error tagging results: [TBD]

### Preliminary run (5,000 reviews, random sample)

| Metric | VADER | RoBERTa |
|---|---|---|
| Overall accuracy | 0.803 | 0.815 |
| Negative F1 | 0.475 | 0.687 |
| Neutral F1 | 0.062 | 0.170 |
| Positive F1 | 0.895 | 0.908 |

| Review length | n | VADER | RoBERTa |
|---|---|---|---|
| Short (≤20 words) | 220 | 0.836 | 0.873 |
| Medium (21–60) | 2,509 | 0.823 | 0.872 |
| Long (>60) | 2,271 | 0.779 | 0.746 |

| Negation | n | VADER | RoBERTa |
|---|---|---|---|
| No | 1,844 | 0.887 | 0.892 |
| Yes | 3,156 | 0.755 | 0.770 |

## Key findings

- [TBD: Summarize the full-run results once available.]
- Neutral reviews are hard for both models. Both have low recall for the neutral class, and the star-based neutral label is the weakest reference.
- Long reviews are the main area where VADER does better than RoBERTa in the preliminary run.

## Limitations

- Star ratings are a proxy for sentiment and contain label noise.
- VADER uses a fixed lexicon and rules, so it misses context and some negation.
- RoBERTa was trained on Twitter text, not product reviews.
- Texts longer than 512 tokens are truncated for RoBERTa.
- Results cover one dataset and one reference-label method.

## Project structure

```
main.py                        # Full pipeline: sampling, VADER, RoBERTa, evaluation
Reviews.csv                    # Input data (not included; download from Kaggle)
roberta_checkpoint.csv         # RoBERTa scores saved during the run (generated)
results_full.csv               # All reviews with predictions (generated)
disagreements_to_tag.csv       # Sample of disagreements for manual tagging (generated)
```

## Requirements

```
pip install nltk pandas numpy scipy scikit-learn transformers torch
```

Install the PyTorch build that matches your hardware. The CPU build works but is slow for large samples. A GPU is recommended for 50,000 reviews.

## How to run

1. Download `Reviews.csv` from Kaggle and place it in the project folder.
2. Set `N` in `main.py` to the sample size you want.
3. Run `python main.py`. The script downloads the NLTK data and the RoBERTa model on first run.
4. If the run is interrupted, run it again. It resumes from `roberta_checkpoint.csv`.
5. Open `disagreements_to_tag.csv`, fill in the `error_type` column, and summarize the counts.

Before running a new sample size, delete `roberta_checkpoint.csv` so every review in the sample comes from the same run.
