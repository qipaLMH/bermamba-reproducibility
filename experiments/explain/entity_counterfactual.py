"""Entity counterfactual from cell 35 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

# ============================================================
# Experiment 1 Revised:
# Type-preserving Single-Entity Masking & Counterfactual Replacement
#
# Purpose:
#   Test whether BerMamba is robust to entity identity changes
#   while preserving the original title structure.
#
#   BERT_MAMBA_ADV, NewsDataset, load_and_process_data,
# ============================================================

import re
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    precision_score, roc_auc_score
)
from transformers import BertTokenizer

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
    OUTPUT_DIR = OUTPUT_ROOT / "explain" / "entity_counterfactual"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)


    # -----------------------------
    # 2. Type-preserving entity banks
    # -----------------------------
    ENTITY_BANKS = {
        "PERSON": [
            "Donald Trump", "Joe Biden", "Barack Obama", "Hillary Clinton",
            "Bernie Sanders", "Nancy Pelosi", "Kamala Harris", "Mike Pence",
            "George Bush", "Ted Cruz", "Marco Rubio", "Elizabeth Warren",
            "Paul Ryan", "Sarah Palin", "John McCain", "Rudy Giuliani",
            "Bill Clinton", "Michelle Obama", "Melania Trump"
        ],
        "ORG": [
            "Clinton Foundation", "Trump Organization", "White House",
            "Supreme Court", "Congress", "Senate", "Pentagon",
            "Republican Party", "Democratic Party", "Fox News", "CNN",
            "New York Times", "Reuters", "FBI", "CIA", "DHS",
            "Department of Justice", "State Department"
        ],
        "GPE": [
            "United States", "America", "California", "Texas", "Florida",
            "Ohio", "New York", "Washington", "Iran", "Iraq",
            "Mexico", "Russia", "China", "Syria", "Afghanistan"
        ]
    }

    # flatten known entities for matching
    ENTITY_PATTERNS = []
    for ent_type, ent_list in ENTITY_BANKS.items():
        for ent in ent_list:
            ENTITY_PATTERNS.append((ent, ent_type))

    # longest-first prevents partial matching:
    # e.g., "Clinton Foundation" before "Clinton"
    ENTITY_PATTERNS = sorted(ENTITY_PATTERNS, key=lambda x: len(x[0]), reverse=True)


    def find_known_entities(text):
        """
        Lexicon-based entity matcher.
        This is stricter than capitalized regex and avoids destroying syntax.
        """
        text = str(text)
        spans = []

        for ent, ent_type in ENTITY_PATTERNS:
            pattern = r"\b" + re.escape(ent) + r"\b"
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                spans.append({
                    "start": m.start(),
                    "end": m.end(),
                    "text": text[m.start():m.end()],
                    "type": ent_type
                })

        # remove overlapping spans, keeping longer earlier matches
        spans = sorted(spans, key=lambda x: (x["start"], -(x["end"] - x["start"])))
        kept = []
        occupied = set()

        for sp in spans:
            token_range = set(range(sp["start"], sp["end"]))
            if occupied & token_range:
                continue
            kept.append(sp)
            occupied |= token_range

        return kept


    def choose_core_entity(text):
        """
        Select one entity per title.
        Priority: PERSON > ORG > GPE.
        This reduces perturbation strength and preserves sentence structure.
        """
        spans = find_known_entities(text)
        if not spans:
            return None

        priority = {"PERSON": 0, "ORG": 1, "GPE": 2}
        spans = sorted(spans, key=lambda x: (priority[x["type"]], x["start"]))
        return spans[0]


    def replace_one_entity_same_type(text):
        """
        Replace only one entity with another entity of the same type.
        """
        text = str(text)
        sp = choose_core_entity(text)

        if sp is None:
            return text, False, "", ""

        ent_type = sp["type"]
        original_ent = sp["text"]

        candidates = [
            x for x in ENTITY_BANKS[ent_type]
            if x.lower() != original_ent.lower()
        ]

        if len(candidates) == 0:
            return text, False, original_ent, ent_type

        replacement = random.choice(candidates)

        new_text = text[:sp["start"]] + replacement + text[sp["end"]:]
        return new_text, True, original_ent, ent_type


    def mask_one_entity_with_type(text):
        """
        Mask only one entity with a type-aware placeholder.
        """
        text = str(text)
        sp = choose_core_entity(text)

        if sp is None:
            return text, False, "", ""

        mask_token = f"[{sp['type']}]"
        new_text = text[:sp["start"]] + mask_token + text[sp["end"]:]
        return new_text, True, sp["text"], sp["type"]


    # -----------------------------
    # 3. Evaluation helpers
    # -----------------------------
    def predict_df(model, df, tokenizer, batch_size=32):
        dataset = NewsDataset(df, tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        probs, preds, labels = [], [], []

        model.eval()
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                y = batch["label"].cpu().numpy()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits, _ = model(ids, mask)

                prob_real = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                pred = torch.argmax(logits, dim=1).detach().cpu().numpy()

                probs.extend(prob_real)
                preds.extend(pred)
                labels.extend(y)

        return np.array(probs), np.array(preds), np.array(labels)


    def compute_metrics(y_true, y_pred, y_prob, setting):
        result = {
            "setting": setting,
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        }

        try:
            result["auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            result["auc"] = np.nan

        return result


    # -----------------------------
    # 4. Load data and build perturbation sets
    # -----------------------------
    _, _, test_df, _ = load_and_process_data(random_seed=SEED)
    test_df = test_df.copy().reset_index(drop=True)

    masked_rows = []
    counter_rows = []
    meta_rows = []

    for idx, row in test_df.iterrows():
        title = row["title"]

        masked_title, masked_changed, masked_ent, masked_type = mask_one_entity_with_type(title)
        counter_title, counter_changed, counter_ent, counter_type = replace_one_entity_same_type(title)

        masked_rows.append(masked_title)
        counter_rows.append(counter_title)

        meta_rows.append({
            "entity_changed": bool(masked_changed or counter_changed),
            "original_entity": counter_ent if counter_ent else masked_ent,
            "entity_type": counter_type if counter_type else masked_type
        })

    masked_df = test_df.copy()
    counter_df = test_df.copy()

    masked_df["title"] = masked_rows
    counter_df["title"] = counter_rows

    meta_df = pd.DataFrame(meta_rows)
    entity_subset_idx = meta_df["entity_changed"].values

    print(f"Total test samples: {len(test_df)}")
    print(f"Perturbed samples with matched entities: {entity_subset_idx.sum()}")
    print(f"Unchanged samples without matched entities: {(~entity_subset_idx).sum()}")

    preview_df = pd.DataFrame({
        "original_title": test_df["title"],
        "masked_title": masked_df["title"],
        "counterfactual_title": counter_df["title"],
        "label": test_df["label"],
        "entity_changed": meta_df["entity_changed"],
        "original_entity": meta_df["original_entity"],
        "entity_type": meta_df["entity_type"]
    })

    print(preview_df[preview_df["entity_changed"]].head(10))


    # -----------------------------
    # 5. Load BerMamba checkpoint
    # -----------------------------
    model_path = CHECKPOINT_DIR / f"best_model_politifact_seed_{SEED}.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Cannot find checkpoint: {model_path}")

    model = BERT_MAMBA_ADV().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    print(f"Loaded model from: {model_path}")


    # -----------------------------
    # 6. Run evaluation
    # -----------------------------
    orig_prob, orig_pred, y_true = predict_df(model, test_df, tokenizer, BATCH_SIZE)
    mask_prob, mask_pred, _ = predict_df(model, masked_df, tokenizer, BATCH_SIZE)
    cf_prob, cf_pred, _ = predict_df(model, counter_df, tokenizer, BATCH_SIZE)

    overall_metrics_df = pd.DataFrame([
        compute_metrics(y_true, orig_pred, orig_prob, "Original-All"),
        compute_metrics(y_true, mask_pred, mask_prob, "Single-Entity-Masked-All"),
        compute_metrics(y_true, cf_pred, cf_prob, "Type-Preserving-Counterfactual-All")
    ])

    print("\n=== Overall Metrics on Full Test Set ===")
    print(overall_metrics_df)


    # -----------------------------
    # 7. Robustness only on perturbed subset
    # -----------------------------
    if entity_subset_idx.sum() > 0:
        subset_metrics_df = pd.DataFrame([
            compute_metrics(
                y_true[entity_subset_idx],
                orig_pred[entity_subset_idx],
                orig_prob[entity_subset_idx],
                "Original-EntitySubset"
            ),
            compute_metrics(
                y_true[entity_subset_idx],
                mask_pred[entity_subset_idx],
                mask_prob[entity_subset_idx],
                "Single-Entity-Masked-EntitySubset"
            ),
            compute_metrics(
                y_true[entity_subset_idx],
                cf_pred[entity_subset_idx],
                cf_prob[entity_subset_idx],
                "Type-Preserving-Counterfactual-EntitySubset"
            )
        ])

        robustness_df = pd.DataFrame([
            {
                "setting": "Single-Entity-Masked",
                "evaluated_samples": int(entity_subset_idx.sum()),
                "prediction_flip_rate": float(np.mean(orig_pred[entity_subset_idx] != mask_pred[entity_subset_idx])),
                "prediction_consistency": float(1.0 - np.mean(orig_pred[entity_subset_idx] != mask_pred[entity_subset_idx])),
                "mean_abs_probability_shift": float(np.mean(np.abs(orig_prob[entity_subset_idx] - mask_prob[entity_subset_idx])))
            },
            {
                "setting": "Type-Preserving-Counterfactual",
                "evaluated_samples": int(entity_subset_idx.sum()),
                "prediction_flip_rate": float(np.mean(orig_pred[entity_subset_idx] != cf_pred[entity_subset_idx])),
                "prediction_consistency": float(1.0 - np.mean(orig_pred[entity_subset_idx] != cf_pred[entity_subset_idx])),
                "mean_abs_probability_shift": float(np.mean(np.abs(orig_prob[entity_subset_idx] - cf_prob[entity_subset_idx])))
            }
        ])

        print("\n=== Metrics on Entity-Perturbed Subset Only ===")
        print(subset_metrics_df)

        print("\n=== Entity Robustness on Perturbed Subset ===")
        print(robustness_df)
    else:
        subset_metrics_df = pd.DataFrame()
        robustness_df = pd.DataFrame()
        print("No matched entities found. Please expand ENTITY_BANKS.")


    # -----------------------------
    # 8. Save case-level results
    # -----------------------------
    case_df = preview_df.copy()
    case_df["prob_real_original"] = orig_prob
    case_df["prob_real_masked"] = mask_prob
    case_df["prob_real_counterfactual"] = cf_prob
    case_df["pred_original"] = orig_pred
    case_df["pred_masked"] = mask_pred
    case_df["pred_counterfactual"] = cf_pred

    case_df["flip_after_masking"] = case_df["pred_original"] != case_df["pred_masked"]
    case_df["flip_after_counterfactual"] = case_df["pred_original"] != case_df["pred_counterfactual"]
    case_df["prob_shift_masked"] = np.abs(case_df["prob_real_original"] - case_df["prob_real_masked"])
    case_df["prob_shift_counterfactual"] = np.abs(case_df["prob_real_original"] - case_df["prob_real_counterfactual"])

    overall_metrics_df.to_csv(f"{OUTPUT_DIR}/overall_metrics.csv", index=False)
    subset_metrics_df.to_csv(f"{OUTPUT_DIR}/entity_subset_metrics.csv", index=False)
    robustness_df.to_csv(f"{OUTPUT_DIR}/entity_robustness.csv", index=False)
    case_df.to_csv(f"{OUTPUT_DIR}/entity_counterfactual_cases.csv", index=False)

    print("\nSaved files:")
    print(f"1. {OUTPUT_DIR}/overall_metrics.csv")
    print(f"2. {OUTPUT_DIR}/entity_subset_metrics.csv")
    print(f"3. {OUTPUT_DIR}/entity_robustness.csv")
    print(f"4. {OUTPUT_DIR}/entity_counterfactual_cases.csv")

    print("\nMost sensitive type-preserving counterfactual cases:")
    print(
        case_df[case_df["entity_changed"]]
        .sort_values("prob_shift_counterfactual", ascending=False)
        .head(10)[
            [
                "original_title",
                "counterfactual_title",
                "label",
                "original_entity",
                "entity_type",
                "pred_original",
                "pred_counterfactual",
                "prob_real_original",
                "prob_real_counterfactual",
                "prob_shift_counterfactual"
            ]
        ]
    )


if __name__ == "__main__":
    main()
