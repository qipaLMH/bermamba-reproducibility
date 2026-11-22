"""Prototype sensitivity from cell 38 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

# ============================================================
# Experiment 4:
# Prototype Count Sensitivity for MultiPrototypeDecoupler
#
# Purpose:
#   Explain why C=4 is selected instead of larger prototype counts.
#
# Only changed component:
#   MultiPrototypeDecoupler(num_prototypes=C)
#
# Other components remain unchanged:
#   - BERT layers 1-6
#   - IB Bridge: 768 -> 384 -> 768
#   - Bidirectional Mamba layers 7-12
#   - RBF-KAN classifier, grid_size=5
#   - same load_and_process_data()
#   - same train_model()
# ============================================================

import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score
)

import sys

sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "main"))
from bermamba_politifact_prng import (
    BidirectionalMambaBertLayer,
    MultiPrototypeDecoupler, NewsDataset, RBFKANLayer,
    load_and_process_data, set_seed, train_model,
)

def main():
    # -----------------------------
    # 1. Config
    # -----------------------------
    SEED = 2024
    EPOCHS = 10
    BATCH_SIZE = 32
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prototype counts to test
    PROTOTYPE_LIST = [1, 2, 4, 8, 16]

    OUTPUT_DIR = OUTPUT_ROOT / "ablation" / "prototype_sensitivity"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(SEED)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)


    # -----------------------------
    # 2. Variable-C BerMamba model
    # -----------------------------
    class BERT_MAMBA_PROTO_ADV(nn.Module):
        """
        BerMamba with variable number of prototypes C.

        This class follows the original BERT_MAMBA_ADV design.
        Only self.enhancer changes:
            MultiPrototypeDecoupler(num_prototypes=C)
        """
        def __init__(self, num_prototypes=4):
            super().__init__()

            self.bert = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True)

            # Same 6+6 BerMamba setting
            for idx in range(6, 12):
                self.bert.encoder.layer[idx] = BidirectionalMambaBertLayer(d_model=768)

            self.enhancer = MultiPrototypeDecoupler(
                hidden_dim=768,
                num_prototypes=num_prototypes
            )

            self.classifier = RBFKANLayer(
                in_features=768,
                out_features=2,
                grid_size=5
            )

        def forward(self, input_ids=None, attention_mask=None):
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            last_hidden_state = outputs.last_hidden_state
            decoupled_feats = self.enhancer(last_hidden_state, attention_mask)
            logits = self.classifier(decoupled_feats)

            return logits, decoupled_feats


    # -----------------------------
    # 3. Evaluation helpers
    # -----------------------------
    def count_params_m(model):
        return sum(p.numel() for p in model.parameters()) / 1e6


    def evaluate_full_metrics(model, loader, device):
        model.eval()

        probs, preds, labels = [], [], []

        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                y = batch["label"].to(device)

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits, _ = model(ids, mask)

                prob_real = torch.softmax(logits, dim=1)[:, 1]
                pred = torch.argmax(logits, dim=1)

                probs.extend(prob_real.detach().cpu().numpy())
                preds.extend(pred.detach().cpu().numpy())
                labels.extend(y.detach().cpu().numpy())

        y_true = np.array(labels)
        y_pred = np.array(preds)
        y_prob = np.array(probs)

        result = {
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


    def measure_single_stream_latency(model, loader, device, warmup_steps=10, measure_steps=50):
        """
        Approximate N=1 latency.
        This is not a replacement for the paper's T4 benchmark,
        but it is useful for comparing prototype-count variants
        under the same runtime environment.
        """
        model.eval()

        samples = []

        for batch in loader:
            ids = batch["input_ids"]
            mask = batch["attention_mask"]

            for i in range(ids.size(0)):
                samples.append({
                    "input_ids": ids[i:i+1].to(device),
                    "attention_mask": mask[i:i+1].to(device)
                })

            if len(samples) >= warmup_steps + measure_steps:
                break

        if len(samples) < warmup_steps + measure_steps:
            measure_steps = max(1, len(samples) - warmup_steps)

        with torch.no_grad():
            for i in range(warmup_steps):
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    _ = model(
                        samples[i]["input_ids"],
                        samples[i]["attention_mask"]
                    )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start = time.perf_counter()

            for i in range(warmup_steps, warmup_steps + measure_steps):
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    _ = model(
                        samples[i]["input_ids"],
                        samples[i]["attention_mask"]
                    )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end = time.perf_counter()

        latency_ms = (end - start) * 1000.0 / measure_steps

        return latency_ms


    # -----------------------------
    # 4. Load data
    # -----------------------------
    print(f"Loading PolitiFact data for seed {SEED}...")

    train_df, val_df, test_df, class_weights = load_and_process_data(
        random_seed=SEED
    )

    train_loader = DataLoader(
        NewsDataset(train_df, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )

    val_loader = DataLoader(
        NewsDataset(val_df, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        NewsDataset(test_df, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # N=1 latency loader
    latency_loader = DataLoader(
        NewsDataset(test_df, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Train:", len(train_df), "Val:", len(val_df), "Test:", len(test_df))


    # -----------------------------
    # 5. Train / load each C variant
    # -----------------------------
    all_rows = []

    for C in PROTOTYPE_LIST:
        print("\n" + "=" * 70)
        print(f"Running Prototype Sensitivity | C = {C}")
        print("=" * 70)

        set_seed(SEED)

        ckpt_path = OUTPUT_DIR / f"best_model_politifact_seed_{SEED}_protoC{C}.pth"

        model = BERT_MAMBA_PROTO_ADV(num_prototypes=C).to(DEVICE)

        if os.path.exists(ckpt_path):
            print(f"Loading existing checkpoint: {ckpt_path}")
            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        else:
            print(f"Training BerMamba with C = {C}...")
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=class_weights,
                epochs=EPOCHS,
                save_path=ckpt_path
            )

            model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))

        metrics = evaluate_full_metrics(model, test_loader, DEVICE)
        latency_ms = measure_single_stream_latency(
            model,
            latency_loader,
            DEVICE,
            warmup_steps=10,
            measure_steps=50
        )

        row = {
            "seed": SEED,
            "num_prototypes_C": C,
            "params_m": count_params_m(model),
            "latency_ms_N1": latency_ms,
            **metrics
        }

        all_rows.append(row)

        print(f"\nResult for C = {C}:")
        print(row)

        del model
        torch.cuda.empty_cache()
        gc.collect()


    # -----------------------------
    # 6. Save and display results
    # -----------------------------
    result_df = pd.DataFrame(all_rows)

    ordered_cols = [
        "seed",
        "num_prototypes_C",
        "params_m",
        "latency_ms_N1",
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_recall",
        "macro_precision",
        "auc"
    ]

    result_df = result_df[ordered_cols]

    save_path = f"{OUTPUT_DIR}/prototype_sensitivity_seed_{SEED}.csv"
    result_df.to_csv(save_path, index=False)

    print("\n=== Experiment 4: Prototype Count Sensitivity ===")
    print(result_df)

    print("\nSaved:")
    print(save_path)


    # -----------------------------
    # 7. Simple Pareto indicator
    # -----------------------------
    best_f1_idx = result_df["macro_f1"].idxmax()
    best_auc_idx = result_df["auc"].idxmax()
    fastest_idx = result_df["latency_ms_N1"].idxmin()

    print("\n=== Quick Summary ===")
    print(
        "Best Macro-F1:",
        result_df.loc[best_f1_idx, "num_prototypes_C"],
        result_df.loc[best_f1_idx, "macro_f1"]
    )

    print(
        "Best AUC:",
        result_df.loc[best_auc_idx, "num_prototypes_C"],
        result_df.loc[best_auc_idx, "auc"]
    )

    print(
        "Fastest N=1 latency:",
        result_df.loc[fastest_idx, "num_prototypes_C"],
        result_df.loc[fastest_idx, "latency_ms_N1"]
    )


if __name__ == "__main__":
    main()
