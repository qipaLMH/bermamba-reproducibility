"""Bridge width control from cell 37 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

# ============================================================
# Experiment 3 Revised:
# Bridge Variant Control with Robustness + Probe Evidence
#
# Compared models:
#   1. Full BerMamba IB:        768 -> 384 -> 768
#   2. Non-bottleneck Control:  768 -> 768 -> 768
#
# Purpose:
#   Check whether the bottleneck improves entity robustness
#   instead of only improving main-task optimization.
#
# Require existing notebook objects:
#   BERT_MAMBA_ADV
#   BiDirectionalMambaBlock
#   MultiPrototypeDecoupler
#   RBFKANLayer
#   load_and_process_data
#   NewsDataset
#   train_model
#   set_seed
# ============================================================

import re
import gc
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import (
    accuracy_score, f1_score, recall_score,
    precision_score, roc_auc_score, balanced_accuracy_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import sys

sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "main"))
from bermamba_politifact_prng import (
    BERT_MAMBA_ADV, BiDirectionalMambaBlock,
    MultiPrototypeDecoupler, NewsDataset, RBFKANLayer,
    load_and_process_data, set_seed, train_model,
)

CHECKPOINT_DIR = Path(os.environ.get(
    "BERMAMBA_CHECKPOINT_DIR", OUTPUT_ROOT / "bermamba_politifact_offline"
))

def main():
    # -----------------------------
    # 1. Config
    # -----------------------------
    SEEDS = [42, 1234, 1314, 999, 2024]
    EPOCHS = 10
    BATCH_SIZE = 32
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUTPUT_DIR = OUTPUT_ROOT / "ablation" / "bridge_width_control"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)


    # -----------------------------
    # 2. Non-bottleneck control model
    # -----------------------------
    class NonBottleneckMambaBertLayer(nn.Module):
        def __init__(self, d_model=768):
            super().__init__()
            self.adapter = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.Dropout(0.1)
            )
            self.bi_mamba = BiDirectionalMambaBlock(d_model)
            self.ln = nn.LayerNorm(d_model)
            self.dropout_rate = 0.1

        def forward(self, hidden_states, *args, **kwargs):
            residual = hidden_states
            out = self.bi_mamba(self.adapter(hidden_states))

            if self.training:
                out = F.dropout(out, p=self.dropout_rate, training=True)

            return (self.ln(out + residual),)


    class BERT_MAMBA_NONBOTTLENECK_ADV(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True)

            for idx in range(6, 12):
                self.bert.encoder.layer[idx] = NonBottleneckMambaBertLayer(d_model=768)

            self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4)
            self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)

        def forward(self, input_ids=None, attention_mask=None):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden_state = outputs.last_hidden_state
            decoupled_feats = self.enhancer(last_hidden_state, attention_mask)
            logits = self.classifier(decoupled_feats)
            return logits, decoupled_feats


    # -----------------------------
    # 3. Entity lexicon for controlled counterfactuals
    # -----------------------------
    ENTITY_BANKS = {
        "PERSON": [
            "Donald Trump", "Trump", "Joe Biden", "Biden",
            "Barack Obama", "Obama", "Hillary Clinton", "Clinton",
            "Bernie Sanders", "Sanders", "Nancy Pelosi", "Pelosi",
            "Kamala Harris", "Harris", "Mike Pence", "Pence",
            "George Bush", "Bush", "Ted Cruz", "Cruz",
            "Marco Rubio", "Rubio", "Elizabeth Warren", "Warren",
            "Paul Ryan", "Ryan", "Sarah Palin", "Palin",
            "John McCain", "McCain", "Rudy Giuliani", "Giuliani",
            "Bill Clinton", "Michelle Obama", "Melania Trump",
            "Denzel Washington", "Kirk Douglas"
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

    ENTITY_PATTERNS = []
    for ent_type, ent_list in ENTITY_BANKS.items():
        for ent in ent_list:
            ENTITY_PATTERNS.append((ent, ent_type))
    ENTITY_PATTERNS = sorted(ENTITY_PATTERNS, key=lambda x: len(x[0]), reverse=True)

    ENTITY_TYPE_TO_ID = {"PERSON": 0, "ORG": 1, "GPE": 2}


    def find_known_entities(text):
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

        spans = sorted(spans, key=lambda x: (x["start"], -(x["end"] - x["start"])))

        kept = []
        occupied = set()

        for sp in spans:
            span_range = set(range(sp["start"], sp["end"]))
            if occupied & span_range:
                continue
            kept.append(sp)
            occupied |= span_range

        return kept


    def choose_core_entity(text):
        spans = find_known_entities(text)
        if len(spans) == 0:
            return None

        priority = {"PERSON": 0, "ORG": 1, "GPE": 2}
        spans = sorted(spans, key=lambda x: (priority[x["type"]], x["start"]))
        return spans[0]


    def get_entity_type(title):
        sp = choose_core_entity(title)
        if sp is None:
            return "NONE"
        return sp["type"]


    def replace_one_entity_same_type(text):
        text = str(text)
        sp = choose_core_entity(text)

        if sp is None:
            return text, False

        ent_type = sp["type"]
        original_ent = sp["text"]

        candidates = [
            x for x in ENTITY_BANKS[ent_type]
            if x.lower() != original_ent.lower()
        ]

        if len(candidates) == 0:
            return text, False

        replacement = random.choice(candidates)
        new_text = text[:sp["start"]] + replacement + text[sp["end"]:]

        return new_text, True


    # -----------------------------
    # 4. Evaluation helpers
    # -----------------------------
    def count_params_m(model):
        return sum(p.numel() for p in model.parameters()) / 1e6


    def evaluate_full_metrics(model, loader):
        model.eval()

        probs, preds, labels = [], [], []

        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                y = batch["label"].to(DEVICE)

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

        out = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        }

        try:
            out["auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            out["auc"] = np.nan

        return out, y_true, y_pred, y_prob


    def predict_df(model, df):
        loader = DataLoader(
            NewsDataset(df, tokenizer),
            batch_size=BATCH_SIZE,
            shuffle=False
        )
        _, y_true, y_pred, y_prob = evaluate_full_metrics(model, loader)
        return y_true, y_pred, y_prob


    # -----------------------------
    # 5. Entity counterfactual robustness
    # -----------------------------
    def run_counterfactual_robustness(model, test_df, seed):
        random.seed(seed)

        cf_df = test_df.copy().reset_index(drop=True)
        changed = []

        new_titles = []
        for title in cf_df["title"]:
            new_title, flag = replace_one_entity_same_type(title)
            new_titles.append(new_title)
            changed.append(flag)

        cf_df["title"] = new_titles
        changed = np.array(changed)

        y_true, orig_pred, orig_prob = predict_df(model, test_df)
        _, cf_pred, cf_prob = predict_df(model, cf_df)

        if changed.sum() == 0:
            return {
                "cf_samples": 0,
                "cf_flip_rate": np.nan,
                "cf_consistency": np.nan,
                "cf_prob_shift": np.nan
            }

        flip_rate = np.mean(orig_pred[changed] != cf_pred[changed])
        prob_shift = np.mean(np.abs(orig_prob[changed] - cf_prob[changed]))

        return {
            "cf_samples": int(changed.sum()),
            "cf_flip_rate": float(flip_rate),
            "cf_consistency": float(1.0 - flip_rate),
            "cf_prob_shift": float(prob_shift)
        }


    # -----------------------------
    # 6. Probe helpers
    # -----------------------------
    def masked_mean_pool(hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).float()
        hidden_states = hidden_states * mask
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return hidden_states.sum(dim=1) / denom


    def extract_adapter_output(model, df):
        dataset = NewsDataset(df, tokenizer)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

        layer6 = model.bert.encoder.layer[6]

        if not hasattr(layer6, "adapter"):
            raise RuntimeError("layer[6] has no adapter.")

        cache = {}

        def post_hook(module, inputs, output):
            cache["after_adapter"] = output.detach().cpu()

        handle = layer6.adapter.register_forward_hook(post_hook)

        feats = []

        model.eval()
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)

                cache.clear()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    _ = model(ids, mask)

                pooled = masked_mean_pool(
                    cache["after_adapter"],
                    batch["attention_mask"].cpu()
                )

                feats.append(pooled.numpy())

        handle.remove()

        return np.concatenate(feats, axis=0)


    def balanced_indices(y, seed=2024, min_class_count=5):
        rng = np.random.default_rng(seed)
        y = np.asarray(y)
        classes = np.unique(y)

        idx_list, counts = [], []

        for c in classes:
            idx = np.where(y == c)[0]
            if len(idx) < min_class_count:
                return np.arange(len(y))
            idx_list.append(idx)
            counts.append(len(idx))

        n = min(counts)

        selected = []
        for idx in idx_list:
            selected.extend(rng.choice(idx, size=n, replace=False).tolist())

        selected = np.array(selected)
        rng.shuffle(selected)

        return selected


    def run_linear_probe(X_train, y_train, X_test, y_test, probe_name, seed):
        train_idx = balanced_indices(y_train, seed=seed)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=seed,
                solver="lbfgs"
            )
        )

        clf.fit(X_train[train_idx], y_train[train_idx])
        pred = clf.predict(X_test)

        return {
            f"{probe_name}_acc": accuracy_score(y_test, pred),
            f"{probe_name}_bal_acc": balanced_accuracy_score(y_test, pred),
            f"{probe_name}_macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)
        }


    def run_adapter_probes(model, train_df, test_df, seed):
        X_train = extract_adapter_output(model, train_df)
        X_test = extract_adapter_output(model, test_df)

        train_entity_type = train_df["title"].apply(get_entity_type)
        test_entity_type = test_df["title"].apply(get_entity_type)

        train_type_mask = train_entity_type.isin(["PERSON", "ORG", "GPE"]).values
        test_type_mask = test_entity_type.isin(["PERSON", "ORG", "GPE"]).values

        y_train_task = train_df["label"].values
        y_test_task = test_df["label"].values

        results = {}

        # Task probe
        results.update(
            run_linear_probe(
                X_train, y_train_task,
                X_test, y_test_task,
                "task_probe",
                seed
            )
        )

        # Entity type probe
        if train_type_mask.sum() > 0 and test_type_mask.sum() > 0:
            y_train_type = train_entity_type[train_type_mask].map(ENTITY_TYPE_TO_ID).values
            y_test_type = test_entity_type[test_type_mask].map(ENTITY_TYPE_TO_ID).values

            if len(np.unique(y_train_type)) >= 2 and len(np.unique(y_test_type)) >= 2:
                results.update(
                    run_linear_probe(
                        X_train[train_type_mask], y_train_type,
                        X_test[test_type_mask], y_test_type,
                        "entity_type_probe",
                        seed
                    )
                )
            else:
                results.update({
                    "entity_type_probe_acc": np.nan,
                    "entity_type_probe_bal_acc": np.nan,
                    "entity_type_probe_macro_f1": np.nan
                })
        else:
            results.update({
                "entity_type_probe_acc": np.nan,
                "entity_type_probe_bal_acc": np.nan,
                "entity_type_probe_macro_f1": np.nan
            })

        return results


    # -----------------------------
    # 7. Main runner
    # -----------------------------
    def load_or_train_control(seed, train_loader, val_loader, class_weights):
        control_path = OUTPUT_DIR / f"best_model_politifact_seed_{seed}_non_bottleneck.pth"

        model = BERT_MAMBA_NONBOTTLENECK_ADV().to(DEVICE)

        if os.path.exists(control_path):
            print(f"Loading existing Non-bottleneck checkpoint: {control_path}")
            model.load_state_dict(torch.load(control_path, map_location=DEVICE, weights_only=True))
        else:
            print(f"Training Non-bottleneck Control for seed {seed}...")
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                class_weights=class_weights,
                epochs=EPOCHS,
                save_path=control_path
            )
            model.load_state_dict(torch.load(control_path, map_location=DEVICE, weights_only=True))

        return model, control_path


    all_rows = []

    for seed in SEEDS:
        print("\n" + "#" * 70)
        print(f"Running Experiment 3 Revised | Seed = {seed}")
        print("#" * 70)

        set_seed(seed)

        train_df, val_df, test_df, class_weights = load_and_process_data(random_seed=seed)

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

        # -------------------------
        # Model A: Full IB BerMamba
        # -------------------------
        ib_path = CHECKPOINT_DIR / f"best_model_politifact_seed_{seed}.pth"
        if not os.path.exists(ib_path):
            raise FileNotFoundError(f"Cannot find original IB checkpoint: {ib_path}")

        print(f"\nLoading Full IB BerMamba: {ib_path}")
        ib_model = BERT_MAMBA_ADV().to(DEVICE)
        ib_model.load_state_dict(torch.load(ib_path, map_location=DEVICE, weights_only=True))

        ib_metrics, _, _, _ = evaluate_full_metrics(ib_model, test_loader)
        ib_cf = run_counterfactual_robustness(ib_model, test_df, seed)
        ib_probe = run_adapter_probes(ib_model, train_df, test_df, seed)

        ib_row = {
            "seed": seed,
            "model": "Full-IB-768-384-768",
            "params_m": count_params_m(ib_model),
            **ib_metrics,
            **ib_cf,
            **ib_probe
        }

        all_rows.append(ib_row)

        del ib_model
        torch.cuda.empty_cache()
        gc.collect()

        # -------------------------
        # Model B: Non-bottleneck
        # -------------------------
        nb_model, nb_path = load_or_train_control(
            seed,
            train_loader,
            val_loader,
            class_weights
        )

        nb_metrics, _, _, _ = evaluate_full_metrics(nb_model, test_loader)
        nb_cf = run_counterfactual_robustness(nb_model, test_df, seed)
        nb_probe = run_adapter_probes(nb_model, train_df, test_df, seed)

        nb_row = {
            "seed": seed,
            "model": "Control-MLP-768-768-768",
            "params_m": count_params_m(nb_model),
            **nb_metrics,
            **nb_cf,
            **nb_probe
        }

        all_rows.append(nb_row)

        del nb_model
        torch.cuda.empty_cache()
        gc.collect()


    # -----------------------------
    # 8. Save and display
    # -----------------------------
    result_df = pd.DataFrame(all_rows)

    ordered_cols = [
        "seed", "model", "params_m",
        "accuracy", "macro_f1", "weighted_f1", "macro_recall",
        "macro_precision", "auc",
        "cf_samples", "cf_flip_rate", "cf_consistency", "cf_prob_shift",
        "entity_type_probe_macro_f1", "entity_type_probe_bal_acc",
        "task_probe_macro_f1", "task_probe_bal_acc"
    ]

    result_df = result_df[[c for c in ordered_cols if c in result_df.columns]]

    save_path = f"{OUTPUT_DIR}/bridge_control_full_summary.csv"
    result_df.to_csv(save_path, index=False)

    print("\n=== Experiment 3 Revised Summary ===")
    print(result_df)

    print("\nSaved:")
    print(save_path)

    if len(SEEDS) > 1:
        mean_std_df = (
            result_df
            .groupby("model")
            .agg(["mean", "std"])
            .reset_index()
        )

        mean_std_path = f"{OUTPUT_DIR}/bridge_control_mean_std.csv"
        mean_std_df.to_csv(mean_std_path, index=False)

        print("\n=== Mean ± Std Summary ===")
        print(mean_std_df)

        print("\nSaved:")
        print(mean_std_path)


if __name__ == "__main__":
    main()
