import os
import re
import numpy as np
import pandas as pd
import torch
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

for pkg in ["vader_lexicon", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

DATA_PATH = "Reviews.csv"
N = 5000
SEED = 42
CHECKPOINT = "roberta_checkpoint.csv"
BATCH = 32
LABELS = ["negative", "neutral", "positive"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

# ---------- Load a reproducible random sample ----------
full = pd.read_csv(DATA_PATH)
data = full.sample(n=N, random_state=SEED).reset_index(drop=True)
data["text"] = data["Text"].astype(str)
print("Sampled rows:", len(data))

def stars_to_label(s):
    if s >= 4:
        return "positive"
    if s <= 2:
        return "negative"
    return "neutral"

data["reference"] = data["Score"].apply(stars_to_label)

# ---------- VADER ----------
sia = SentimentIntensityAnalyzer()

def vader_label(c):
    if c >= 0.05:
        return "positive"
    if c <= -0.05:
        return "negative"
    return "neutral"

data["vader_compound"] = data["text"].apply(lambda t: sia.polarity_scores(t)["compound"])
data["vader_pred"] = data["vader_compound"].apply(vader_label)

# ---------- RoBERTa with checkpointing ----------
model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
tok = AutoTokenizer.from_pretrained(model_name)
mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE).eval()
id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
label2idx = {v: k for k, v in id2label.items()}

done_ids = set()
if os.path.exists(CHECKPOINT):
    done_ids = set(pd.read_csv(CHECKPOINT)["Id"])
    print("Resuming: already scored", len(done_ids))

todo = data[~data["Id"].isin(done_ids)].copy()
todo["_len"] = todo["text"].str.len()
todo = todo.sort_values("_len")   # similar lengths batch together, less padding

def flush(rows):
    if rows:
        pd.DataFrame(rows).to_csv(CHECKPOINT, mode="a",
                                  header=not os.path.exists(CHECKPOINT), index=False)

rows = []
for start in range(0, len(todo), BATCH):
    chunk = todo.iloc[start:start + BATCH]
    enc = tok(chunk["text"].tolist(), return_tensors="pt", padding=True,
              truncation=True, max_length=512)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        probs = softmax(mdl(**enc).logits.cpu().numpy(), axis=1)
    for id_, p in zip(chunk["Id"], probs):
        rows.append({
            "Id": id_,
            "roberta_pred": id2label[int(p.argmax())],
            "roberta_neg": p[label2idx["negative"]],
            "roberta_neu": p[label2idx["neutral"]],
            "roberta_pos": p[label2idx["positive"]],
        })
    if len(rows) >= 2000:
        flush(rows)
        rows = []
    if (start // BATCH) % 100 == 0:
        print(f"RoBERTa progress: {start + len(chunk)}/{len(todo)}")
flush(rows)

rob = pd.read_csv(CHECKPOINT).drop_duplicates("Id")
data = data.merge(rob, on="Id", how="left")
missing = data["roberta_pred"].isna().sum()
print("Rows without RoBERTa output:", missing)

# ---------- Rubric 1 & 2: accuracy, precision, recall, F1 ----------
def evaluate(pred_col):
    y, p = data["reference"], data[pred_col]
    acc = accuracy_score(y, p)
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
    per_class = pd.DataFrame({"precision": prec, "recall": rec, "f1": f1}, index=LABELS)
    cm = pd.DataFrame(confusion_matrix(y, p, labels=LABELS), index=LABELS, columns=LABELS)
    return acc, per_class, cm

for name, col in [("VADER", "vader_pred"), ("RoBERTa", "roberta_pred")]:
    acc, per_class, cm = evaluate(col)
    print(f"\n=== {name} === Accuracy: {acc:.3f}")
    print(per_class.round(3))
    print("Confusion matrix (rows = reference, columns = predicted):")
    print(cm)

# ---------- Rubric 3: accuracy by review length ----------
data["word_count"] = data["text"].str.split().str.len()
data["length_bucket"] = pd.cut(data["word_count"], bins=[0, 20, 60, 100000],
                               labels=["short (<=20 words)", "medium (21-60)", "long (>60)"])
data["vader_correct"] = data["vader_pred"] == data["reference"]
data["roberta_correct"] = data["roberta_pred"] == data["reference"]

by_length = data.groupby("length_bucket", observed=True).agg(
    n=("Id", "count"),
    vader_accuracy=("vader_correct", "mean"),
    roberta_accuracy=("roberta_correct", "mean"),
)
print("\n=== Accuracy by review length ===")
print(by_length.round(3))

# ---------- Rubric 4: accuracy with and without negation ----------
NEGATION = re.compile(r"\b(not|no|never|nothing|nobody)\b|n't\b", re.IGNORECASE)
data["has_negation"] = data["text"].apply(lambda t: bool(NEGATION.search(t)))

by_negation = data.groupby("has_negation").agg(
    n=("Id", "count"),
    vader_accuracy=("vader_correct", "mean"),
    roberta_accuracy=("roberta_correct", "mean"),
)
print("\n=== Accuracy with and without negation ===")
print(by_negation.round(3))

# ---------- Rubric 5: sample of disagreements for manual tagging ----------
disagree = data[data["vader_pred"] != data["roberta_pred"]]
print(f"\nTotal disagreements: {len(disagree)}")
to_tag = disagree.sample(n=min(200, len(disagree)), random_state=SEED).copy()
to_tag["error_type"] = ""   # sarcasm / negation / mixed / label_noise / other
to_tag["notes"] = ""
to_tag[["Id", "text", "Score", "reference", "vader_pred", "roberta_pred",
        "error_type", "notes"]].to_csv("disagreements_to_tag.csv", index=False)
print("Exported 200-review tagging sample to disagreements_to_tag.csv")

data.to_csv("results_full.csv", index=False)
print("Saved results_full.csv")
