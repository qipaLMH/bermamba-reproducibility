"""Error analysis from cell 39 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

# ============================================================
# Experiment 5:
# Error Type and Failure Case Analysis
#
# Purpose:
#   Analyze where BerMamba still fails under the title-only setting.
#
#   BERT_MAMBA_ADV
#   NewsDataset
#   load_and_process_data
#   set_seed
# ============================================================

import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from sklearn.metrics import confusion_matrix, classification_report

import sys

sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "main"))
from bermamba_politifact_offline import BERT_MAMBA_ADV, NewsDataset, load_and_process_data, set_seed

CHECKPOINT_DIR = Path(os.environ.get(
    "BERMAMBA_CHECKPOINT_DIR", OUTPUT_ROOT / "bermamba_politifact_offline"
))

def main():
    # -----------------------------
    # 1. Config
    # -----------------------------
    SEED = int(os.environ.get("BERMAMBA_SEED", "2024"))
    BATCH_SIZE = 32
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUTPUT_DIR = OUTPUT_ROOT / "explain" / "error_analysis"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)


    # -----------------------------
    # 2. Load PolitiFact test split
    # -----------------------------
    _, _, test_df, _ = load_and_process_data(random_seed=SEED)
    test_df = test_df.copy().reset_index(drop=True)

    print(f"Loaded test samples: {len(test_df)}")
    print(test_df["label"].value_counts())


    # -----------------------------
    # 3. Load trained BerMamba
    # -----------------------------
    model_path = CHECKPOINT_DIR / f"best_model_politifact_seed_{SEED}.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Cannot find checkpoint: {model_path}")

    model = BERT_MAMBA_ADV().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    print(f"Loaded model from: {model_path}")


    # -----------------------------
    # 4. Prediction
    # -----------------------------
    def predict_with_probs(model, df):
        dataset = NewsDataset(df, tokenizer)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

        all_probs_real = []
        all_probs_fake = []
        all_preds = []
        all_labels = []

        model.eval()
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                y = batch["label"].cpu().numpy()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits, _ = model(ids, mask)

                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                preds = np.argmax(probs, axis=1)

                all_probs_fake.extend(probs[:, 0])
                all_probs_real.extend(probs[:, 1])
                all_preds.extend(preds)
                all_labels.extend(y)

        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs_fake),
            np.array(all_probs_real)
        )


    y_true, y_pred, prob_fake, prob_real = predict_with_probs(model, test_df)


    # -----------------------------
    # 5. Build case-level dataframe
    # label: 0 = Fake, 1 = Real
    # -----------------------------
    case_df = test_df.copy()
    case_df["pred"] = y_pred
    case_df["prob_fake"] = prob_fake
    case_df["prob_real"] = prob_real
    case_df["confidence"] = np.maximum(prob_fake, prob_real)
    case_df["correct"] = case_df["label"] == case_df["pred"]

    def outcome(row):
        if row["label"] == 0 and row["pred"] == 0:
            return "TN_correct_fake"
        if row["label"] == 1 and row["pred"] == 1:
            return "TP_correct_real"
        if row["label"] == 0 and row["pred"] == 1:
            return "FP_fake_pred_real"
        if row["label"] == 1 and row["pred"] == 0:
            return "FN_real_pred_fake"

    case_df["outcome"] = case_df.apply(outcome, axis=1)


    # -----------------------------
    # 6. Lightweight linguistic/error tags
    # -----------------------------
    ENTITY_TERMS = [
        "Trump", "Donald Trump", "Biden", "Joe Biden", "Obama", "Barack Obama",
        "Clinton", "Hillary Clinton", "Pelosi", "Pence", "Cruz", "Sanders",
        "Ryan", "Palin", "Washington", "America", "United States", "Iran",
        "Iraq", "Russia", "China", "Mexico", "Congress", "Senate", "White House",
        "FBI", "CIA", "DHS", "Fox News", "CNN", "Reuters", "New York Times"
    ]

    SENSATIONAL_TERMS = [
        "BREAKING", "SHOCKING", "BOMBSHELL", "EXPOSED", "WOW", "MUST SEE",
        "DESTROYED", "HUMILIATED", "SECRET", "LEAKED", "CAUGHT", "CONFIRMS"
    ]

    NEGATION_TERMS = [
        "not", "no", "never", "without", "false", "fake", "hoax", "deny",
        "denies", "denied", "debunked"
    ]

    QUOTE_PATTERNS = [
        "\"", "“", "”", "'", "‘", "’", ":", "says", "said", "claims", "claimed"
    ]

    NUMERIC_PATTERN = re.compile(r"\b\d+[%]?\b")


    def contains_any(text, terms):
        text_low = str(text).lower()
        return any(term.lower() in text_low for term in terms)


    def count_known_entities(text):
        text = str(text)
        count = 0
        for ent in ENTITY_TERMS:
            pattern = r"\b" + re.escape(ent) + r"\b"
            if re.search(pattern, text, flags=re.IGNORECASE):
                count += 1
        return count


    def assign_error_tags(title):
        title = str(title)
        tags = []

        ent_count = count_known_entities(title)

        if ent_count >= 2:
            tags.append("entity_dense")
        elif ent_count == 1:
            tags.append("single_entity")

        if contains_any(title, SENSATIONAL_TERMS):
            tags.append("sensational_clickbait")

        if contains_any(title, NEGATION_TERMS):
            tags.append("negation_or_debunking")

        if contains_any(title, QUOTE_PATTERNS):
            tags.append("quotation_or_claim")

        if NUMERIC_PATTERN.search(title):
            tags.append("numeric_claim")

        if len(title.split()) <= 6:
            tags.append("very_short_title")

        if len(tags) == 0:
            tags.append("other")

        return "|".join(tags)


    case_df["error_tags"] = case_df["title"].apply(assign_error_tags)


    # -----------------------------
    # 7. Summaries
    # -----------------------------
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["True Fake(0)", "True Real(1)"],
        columns=["Pred Fake(0)", "Pred Real(1)"]
    )

    print("\n=== Confusion Matrix ===")
    print(cm_df)

    print("\n=== Classification Report ===")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["Fake", "Real"],
        digits=4
    ))

    outcome_summary = (
        case_df
        .groupby("outcome")
        .agg(
            count=("title", "count"),
            mean_confidence=("confidence", "mean"),
            mean_prob_real=("prob_real", "mean"),
            mean_prob_fake=("prob_fake", "mean")
        )
        .reset_index()
    )

    print("\n=== Outcome Summary ===")
    print(outcome_summary)

    tag_rows = []
    for _, row in case_df.iterrows():
        for tag in row["error_tags"].split("|"):
            tag_rows.append({
                "tag": tag,
                "outcome": row["outcome"],
                "correct": row["correct"],
                "confidence": row["confidence"]
            })

    tag_df = pd.DataFrame(tag_rows)

    tag_summary = (
        tag_df
        .groupby("tag")
        .agg(
            total=("tag", "count"),
            error_count=("correct", lambda x: int((~x).sum())),
            error_rate=("correct", lambda x: float((~x).mean())),
            mean_confidence=("confidence", "mean")
        )
        .reset_index()
        .sort_values("error_rate", ascending=False)
    )

    print("\n=== Error Rate by Linguistic Tag ===")
    print(tag_summary)


    # -----------------------------
    # 8. Most confident errors
    # -----------------------------
    error_df = case_df[~case_df["correct"]].copy()
    error_df = error_df.sort_values("confidence", ascending=False)

    print("\n=== Most Confident Errors ===")
    print(
        error_df[
            [
                "title",
                "label",
                "pred",
                "prob_fake",
                "prob_real",
                "confidence",
                "outcome",
                "error_tags"
            ]
        ].head(15)
    )


    # -----------------------------
    # 9. Low-confidence correct cases
    # -----------------------------
    correct_df = case_df[case_df["correct"]].copy()
    correct_df = correct_df.sort_values("confidence", ascending=True)

    print("\n=== Low-Confidence Correct Cases ===")
    print(
        correct_df[
            [
                "title",
                "label",
                "pred",
                "prob_fake",
                "prob_real",
                "confidence",
                "outcome",
                "error_tags"
            ]
        ].head(15)
    )


    # -----------------------------
    # 10. Save files
    # -----------------------------
    case_df.to_csv(f"{OUTPUT_DIR}/case_level_predictions.csv", index=False)
    error_df.to_csv(f"{OUTPUT_DIR}/error_cases_sorted_by_confidence.csv", index=False)
    outcome_summary.to_csv(f"{OUTPUT_DIR}/outcome_summary.csv", index=False)
    tag_summary.to_csv(f"{OUTPUT_DIR}/error_tag_summary.csv", index=False)
    cm_df.to_csv(f"{OUTPUT_DIR}/confusion_matrix.csv")

    print("\nSaved files:")
    print(f"1. {OUTPUT_DIR}/case_level_predictions.csv")
    print(f"2. {OUTPUT_DIR}/error_cases_sorted_by_confidence.csv")
    print(f"3. {OUTPUT_DIR}/outcome_summary.csv")
    print(f"4. {OUTPUT_DIR}/error_tag_summary.csv")
    print(f"5. {OUTPUT_DIR}/confusion_matrix.csv")


if __name__ == "__main__":
    main()
