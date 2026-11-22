"""Bridge representation probe from cell 36 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

# ============================================================
# Experiment 2 Revised:
# IB Bridge Probing with Entity Presence, Entity Type, and MI Ratio
#
# Purpose:
#   Test whether the IB Bridge reduces entity-related shortcut signals
#   relative to task-relevant fake/real information.
#
#   BERT_MAMBA_ADV()
#   NewsDataset
#   load_and_process_data(random_seed)
#   set_seed
#   best_model_politifact_seed_{seed}.pth
# ============================================================

import re
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from transformers import BertTokenizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from sklearn.feature_selection import mutual_info_classif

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

    OUTPUT_DIR = OUTPUT_ROOT / "explain" / "bridge_representation_probe"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)


    # -----------------------------
    # 2. Entity lexicon
    #    Keep this lightweight and reproducible.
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

    # longest first, e.g., "Denzel Washington" before "Washington"
    ENTITY_PATTERNS = sorted(ENTITY_PATTERNS, key=lambda x: len(x[0]), reverse=True)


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
        """
        Pick one core entity per title.
        Priority follows the previous counterfactual experiment:
        PERSON > ORG > GPE.
        """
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


    ENTITY_TYPE_TO_ID = {
        "PERSON": 0,
        "ORG": 1,
        "GPE": 2
    }


    # -----------------------------
    # 3. Representation extraction
    # -----------------------------
    def masked_mean_pool(hidden_states, attention_mask):
        """
        hidden_states: [B, L, H]
        attention_mask: [B, L]
        """
        mask = attention_mask.unsqueeze(-1).float()
        hidden_states = hidden_states * mask
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return hidden_states.sum(dim=1) / denom


    def extract_before_after_ib(model, df, tokenizer, batch_size=32):
        """
        Extract representations immediately before and after the first IB Bridge:
          model.bert.encoder.layer[6].adapter

        Before IB: input of adapter
        After  IB: output of adapter
        """
        dataset = NewsDataset(df, tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        layer6 = model.bert.encoder.layer[6]

        if not hasattr(layer6, "adapter"):
            raise RuntimeError("layer[6] has no adapter. Please check BidirectionalMambaBertLayer.")

        cache = {}

        def pre_hook(module, inputs):
            cache["before_ib"] = inputs[0].detach().cpu()

        def post_hook(module, inputs, output):
            cache["after_ib"] = output.detach().cpu()

        h_pre = layer6.adapter.register_forward_pre_hook(pre_hook)
        h_post = layer6.adapter.register_forward_hook(post_hook)

        before_list = []
        after_list = []

        model.eval()

        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)

                cache.clear()

                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    _ = model(ids, mask)

                before_pool = masked_mean_pool(
                    cache["before_ib"],
                    batch["attention_mask"].cpu()
                )
                after_pool = masked_mean_pool(
                    cache["after_ib"],
                    batch["attention_mask"].cpu()
                )

                before_list.append(before_pool.numpy())
                after_list.append(after_pool.numpy())

        h_pre.remove()
        h_post.remove()

        X_before = np.concatenate(before_list, axis=0)
        X_after = np.concatenate(after_list, axis=0)

        return X_before, X_after


    # -----------------------------
    # 4. Balanced sampling for probes and MI
    # -----------------------------
    def balanced_indices(y, seed=2024, min_class_count=5):
        """
        Return class-balanced indices.
        This avoids the NONE class or majority fake/real class dominating the probe.
        """
        rng = np.random.default_rng(seed)
        y = np.asarray(y)
        classes = np.unique(y)

        class_indices = []
        counts = []

        for c in classes:
            idx = np.where(y == c)[0]
            if len(idx) < min_class_count:
                return np.arange(len(y))
            class_indices.append(idx)
            counts.append(len(idx))

        n = min(counts)

        selected = []
        for idx in class_indices:
            chosen = rng.choice(idx, size=n, replace=False)
            selected.extend(chosen.tolist())

        selected = np.array(selected)
        rng.shuffle(selected)

        return selected


    def run_probe(X_train, y_train, X_test, y_test, name, seed=2024):
        """
        Linear probe with balanced training subset.
        """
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
            "probe": name,
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(y_test)),
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0)
        }


    def mi_summary(X, y, name, seed=2024):
        """
        Mutual information on balanced samples.
        """
        idx = balanced_indices(y, seed=seed)
        X_bal = X[idx]
        y_bal = np.asarray(y)[idx]

        mi = mutual_info_classif(
            X_bal,
            y_bal,
            discrete_features=False,
            random_state=seed
        )

        return {
            "representation": name,
            "samples": int(len(idx)),
            "mi_mean": float(np.mean(mi)),
            "mi_top20_mean": float(np.mean(np.sort(mi)[-20:])),
            "mi_max": float(np.max(mi))
        }


    # -----------------------------
    # 5. Load data
    # -----------------------------
    train_df, val_df, test_df, _ = load_and_process_data(random_seed=SEED)

    train_df = train_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)

    train_entity_type = train_df["title"].apply(get_entity_type)
    test_entity_type = test_df["title"].apply(get_entity_type)

    train_presence = (train_entity_type != "NONE").astype(int).values
    test_presence = (test_entity_type != "NONE").astype(int).values

    train_task = train_df["label"].values
    test_task = test_df["label"].values

    print("Train entity distribution:")
    print(train_entity_type.value_counts())

    print("\nTest entity distribution:")
    print(test_entity_type.value_counts())


    # -----------------------------
    # 6. Load model checkpoint
    # -----------------------------
    model_path = CHECKPOINT_DIR / f"best_model_politifact_seed_{SEED}.pth"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Cannot find checkpoint: {model_path}")

    model = BERT_MAMBA_ADV().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()

    print(f"\nLoaded model from: {model_path}")


    # -----------------------------
    # 7. Extract representations
    # -----------------------------
    print("\nExtracting train representations...")
    X_train_before, X_train_after = extract_before_after_ib(
        model, train_df, tokenizer, BATCH_SIZE
    )

    print("Extracting test representations...")
    X_test_before, X_test_after = extract_before_after_ib(
        model, test_df, tokenizer, BATCH_SIZE
    )

    print("\nRepresentation shapes:")
    print("Before IB train:", X_train_before.shape)
    print("After  IB train:", X_train_after.shape)
    print("Before IB test :", X_test_before.shape)
    print("After  IB test :", X_test_after.shape)


    # -----------------------------
    # 8. Probe A: Entity Presence, NONE vs ENTITY
    # -----------------------------
    presence_probe_df = pd.DataFrame([
        run_probe(
            X_train_before, train_presence,
            X_test_before, test_presence,
            "EntityPresence-BeforeIB",
            seed=SEED
        ),
        run_probe(
            X_train_after, train_presence,
            X_test_after, test_presence,
            "EntityPresence-AfterIB",
            seed=SEED
        )
    ])

    print("\n=== Probe A: Entity Presence, NONE vs ENTITY ===")
    print(presence_probe_df)


    # -----------------------------
    # 9. Probe B: Entity Type, PERSON vs ORG vs GPE
    #    Only entity-containing samples are used.
    # -----------------------------
    train_type_mask = train_entity_type.isin(["PERSON", "ORG", "GPE"]).values
    test_type_mask = test_entity_type.isin(["PERSON", "ORG", "GPE"]).values

    y_train_type = train_entity_type[train_type_mask].map(ENTITY_TYPE_TO_ID).values
    y_test_type = test_entity_type[test_type_mask].map(ENTITY_TYPE_TO_ID).values

    type_probe_df = pd.DataFrame()

    if len(np.unique(y_train_type)) >= 2 and len(np.unique(y_test_type)) >= 2:
        type_probe_df = pd.DataFrame([
            run_probe(
                X_train_before[train_type_mask],
                y_train_type,
                X_test_before[test_type_mask],
                y_test_type,
                "EntityType-BeforeIB",
                seed=SEED
            ),
            run_probe(
                X_train_after[train_type_mask],
                y_train_type,
                X_test_after[test_type_mask],
                y_test_type,
                "EntityType-AfterIB",
                seed=SEED
            )
        ])

        print("\n=== Probe B: Entity Type, PERSON vs ORG vs GPE ===")
        print(type_probe_df)
    else:
        print("\nEntity type probe skipped: not enough entity-type classes in train/test.")


    # -----------------------------
    # 10. Probe C: Fake/Real task information
    # -----------------------------
    task_probe_df = pd.DataFrame([
        run_probe(
            X_train_before, train_task,
            X_test_before, test_task,
            "FakeReal-BeforeIB",
            seed=SEED
        ),
        run_probe(
            X_train_after, train_task,
            X_test_after, test_task,
            "FakeReal-AfterIB",
            seed=SEED
        )
    ])

    print("\n=== Probe C: Fake/Real Task Information ===")
    print(task_probe_df)


    # -----------------------------
    # 11. MI analysis
    # -----------------------------
    mi_rows = []

    # Presence MI
    mi_rows.append(mi_summary(X_train_before, train_presence, "EntityPresence-BeforeIB", seed=SEED))
    mi_rows.append(mi_summary(X_train_after, train_presence, "EntityPresence-AfterIB", seed=SEED))

    # Type MI, only entity subset
    if len(np.unique(y_train_type)) >= 2:
        mi_rows.append(mi_summary(X_train_before[train_type_mask], y_train_type, "EntityType-BeforeIB", seed=SEED))
        mi_rows.append(mi_summary(X_train_after[train_type_mask], y_train_type, "EntityType-AfterIB", seed=SEED))

    # Task MI
    mi_rows.append(mi_summary(X_train_before, train_task, "FakeReal-BeforeIB", seed=SEED))
    mi_rows.append(mi_summary(X_train_after, train_task, "FakeReal-AfterIB", seed=SEED))

    mi_df = pd.DataFrame(mi_rows)

    print("\n=== Mutual Information Summary ===")
    print(mi_df)


    # -----------------------------
    # 12. Relative MI ratios
    # -----------------------------
    def get_mi_mean(name):
        row = mi_df[mi_df["representation"] == name]
        if len(row) == 0:
            return np.nan
        return float(row["mi_mean"].iloc[0])


    presence_before = get_mi_mean("EntityPresence-BeforeIB")
    presence_after = get_mi_mean("EntityPresence-AfterIB")
    task_before = get_mi_mean("FakeReal-BeforeIB")
    task_after = get_mi_mean("FakeReal-AfterIB")

    type_before = get_mi_mean("EntityType-BeforeIB")
    type_after = get_mi_mean("EntityType-AfterIB")

    ratio_df = pd.DataFrame([
        {
            "ratio": "EntityPresence_MI / Task_MI",
            "before_ib": presence_before / (task_before + 1e-12),
            "after_ib": presence_after / (task_after + 1e-12),
            "relative_change": (
                (presence_after / (task_after + 1e-12))
                - (presence_before / (task_before + 1e-12))
            )
        },
        {
            "ratio": "EntityType_MI / Task_MI",
            "before_ib": type_before / (task_before + 1e-12) if not np.isnan(type_before) else np.nan,
            "after_ib": type_after / (task_after + 1e-12) if not np.isnan(type_after) else np.nan,
            "relative_change": (
                (type_after / (task_after + 1e-12))
                - (type_before / (task_before + 1e-12))
            ) if not np.isnan(type_before) else np.nan
        }
    ])

    print("\n=== Relative Entity-to-Task MI Ratio ===")
    print(ratio_df)


    # -----------------------------
    # 13. Save results
    # -----------------------------
    presence_probe_df.to_csv(f"{OUTPUT_DIR}/presence_probe.csv", index=False)
    type_probe_df.to_csv(f"{OUTPUT_DIR}/type_probe.csv", index=False)
    task_probe_df.to_csv(f"{OUTPUT_DIR}/task_probe.csv", index=False)
    mi_df.to_csv(f"{OUTPUT_DIR}/mi_summary.csv", index=False)
    ratio_df.to_csv(f"{OUTPUT_DIR}/entity_to_task_mi_ratio.csv", index=False)

    np.save(f"{OUTPUT_DIR}/X_train_before_ib.npy", X_train_before)
    np.save(f"{OUTPUT_DIR}/X_train_after_ib.npy", X_train_after)
    np.save(f"{OUTPUT_DIR}/X_test_before_ib.npy", X_test_before)
    np.save(f"{OUTPUT_DIR}/X_test_after_ib.npy", X_test_after)

    print("\nSaved files:")
    print(f"1. {OUTPUT_DIR}/presence_probe.csv")
    print(f"2. {OUTPUT_DIR}/type_probe.csv")
    print(f"3. {OUTPUT_DIR}/task_probe.csv")
    print(f"4. {OUTPUT_DIR}/mi_summary.csv")
    print(f"5. {OUTPUT_DIR}/entity_to_task_mi_ratio.csv")


if __name__ == "__main__":
    main()
