"""Current five-seed DeBERTa-V3 comparison on PolitiFact (notebook cell 28 recipe)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
import re
import random
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import warnings
import copy
import gc

# ================= Configuration =================
# 禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using Device: {DEVICE}")

# 数据路径
REAL_PATH = DATA_DIR / "politifact" / "politifact_real.csv"
FAKE_PATH = DATA_DIR / "politifact" / "politifact_fake.csv"

MODEL_NAME = os.environ.get("BERMAMBA_DEBERTA_MODEL", "microsoft/deberta-v3-base")
BATCH_SIZE = 16
MAX_LEN = 128
EPOCHS = 10      # 修改为10轮

# 测试的锦鲤种子列表 (将888替换为了999)
TEST_SEEDS = [4, 42, 999, 1314, 2024]

warnings.filterwarnings("ignore")

def set_seed(seed):
    """设置 Python / NumPy / PyTorch 随机种子，保证每个 seed 的数据切分与训练可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ================= 1. Data Loading (Matched to BerMamba) =================
# IMPORTANT:
# This baseline intentionally uses the SAME ORIGINAL PolitiFact title pool as BerMamba:
#   1) keep only the title column and drop missing titles;
#   2) label Real=1 and Fake=0 (same mapping as BerMamba);
#   3) concatenate Real first, Fake second;
#   4) perform exact global deduplication on the ORIGINAL title string;
#   5) do NOT apply extra prefix/bracket/short-text cleaning before deduplication.
#
# With the dataset version used in the manuscript this should yield:
#   Total=983, Real=557, Fake=426.
EXPECTED_TOTAL = 983
EXPECTED_REAL = 557
EXPECTED_FAKE = 426

def load_data():
    print("📂 Loading PolitiFact Data with the BerMamba-matched preprocessing protocol...")
    try:
        df_real = pd.read_csv(REAL_PATH)[['title']].dropna().copy()
        df_fake = pd.read_csv(FAKE_PATH)[['title']].dropna().copy()

        # Match BerMamba label semantics exactly.
        df_real['label'] = 1  # Real
        df_fake['label'] = 0  # Fake

        # Match BerMamba row order and exact-title global deduplication.
        df = pd.concat([df_real, df_fake], ignore_index=True)
        before_dedup = len(df)
        df = df.drop_duplicates(subset=['title']).reset_index(drop=True)

        n_real = int((df['label'] == 1).sum())
        n_fake = int((df['label'] == 0).sum())

        print(
            f"   Exact global deduplication: {before_dedup} -> {len(df)} samples "
            f"(Real={n_real}, Fake={n_fake})"
        )

        # Hard checks prevent accidentally comparing against a different preprocessing pool.
        if len(df) != EXPECTED_TOTAL or n_real != EXPECTED_REAL or n_fake != EXPECTED_FAKE:
            raise ValueError(
                "PolitiFact pool does not match the BerMamba manuscript protocol. "
                f"Expected Total/Real/Fake = {EXPECTED_TOTAL}/{EXPECTED_REAL}/{EXPECTED_FAKE}, "
                f"but obtained {len(df)}/{n_real}/{n_fake}. "
                "Check dataset version/path before running the comparison."
            )

        return df

    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

class TitleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ================= 2. Functions =================
def train_epoch(model, data_loader, optimizer, device, scheduler, class_weights):
    model.train()
    losses = []
    loss_fct = nn.CrossEntropyLoss(weight=class_weights)

    for d in data_loader:
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fct(outputs.logits, labels)
        losses.append(loss.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    return np.mean(losses)

def eval_model(model, data_loader, device, *, include_class_metrics=False):
    model.eval()
    predictions, prediction_probs, real_values = [], [], []

    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            predictions.extend(preds.cpu().tolist())
            prediction_probs.extend(probs[:, 1].cpu().tolist())  # class 1 = Real, matching BerMamba
            real_values.extend(labels.cpu().tolist())

    acc = accuracy_score(real_values, predictions)
    f1_macro = f1_score(real_values, predictions, average='macro')
    try:
        auc = roc_auc_score(real_values, prediction_probs)
    except:
        auc = 0.5

    if include_class_metrics:
        precision = precision_score(real_values, predictions, labels=[0, 1], average='macro', zero_division=0)
        recall = recall_score(real_values, predictions, labels=[0, 1], average='macro', zero_division=0)
        return acc, f1_macro, auc, precision, recall
    return acc, f1_macro, auc

# ================= 3. Main Logic (Multi-Seed Run) =================
if __name__ == '__main__':
    # 提前在循环外构建与 BerMamba 完全一致的 983 条原始标题池
    df = load_data()

    if df is not None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        all_test_acc = []
        all_test_f1 = []
        all_test_auc = []
        all_test_precision = []
        all_test_recall = []

        for seed in TEST_SEEDS:
            print("\n" + "🔥"*25)
            print(f"🔥 STARTING EXPERIMENT WITH SEED: {seed}")
            print("🔥"*25)

            # 1. 严格重置全局状态
            set_seed(seed)

            # 2. 根据当前种子切分数据: 80% Train, 10% Val, 10% Test
            df_train, df_temp = train_test_split(df, test_size=0.2, random_state=seed, stratify=df['label'])
            df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=seed, stratify=df_temp['label'])

            # 重置索引，断绝切片关联
            df_train = df_train.reset_index(drop=True)
            df_val = df_val.reset_index(drop=True)
            df_test = df_test.reset_index(drop=True)

            print(f"Data Split -> Train: {len(df_train)} | Val: {len(df_val)} | Test: {len(df_test)}")

            # For the 983-sample BerMamba pool, sklearn's 80/10/10 split gives 786/98/99.
            if (len(df_train), len(df_val), len(df_test)) != (786, 98, 99):
                raise RuntimeError(
                    f"Unexpected split sizes for seed {seed}: "
                    f"{len(df_train)}/{len(df_val)}/{len(df_test)}; expected 786/98/99."
                )

            # 3. 计算动态类别权重（仅基于 Train；标签与 BerMamba 一致：0=Fake, 1=Real）
            num_fake = len(df_train[df_train['label'] == 0])
            num_real = len(df_train[df_train['label'] == 1])
            weight_fake = len(df_train) / (2.0 * num_fake) if num_fake > 0 else 1.0
            weight_real = len(df_train) / (2.0 * num_real) if num_real > 0 else 1.0
            class_weights = torch.tensor(
                [weight_fake, weight_real], dtype=torch.float
            ).to(DEVICE)

            # 4. 构造 DataLoader
            train_ds = TitleDataset(df_train.title.values, df_train.label.values, tokenizer, MAX_LEN)
            val_ds = TitleDataset(df_val.title.values, df_val.label.values, tokenizer, MAX_LEN)
            test_ds = TitleDataset(df_test.title.values, df_test.label.values, tokenizer, MAX_LEN)

            train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
            val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

            # 5. 重新初始化模型 (确保每次都是白板预训练权重)
            model = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=2, weights_only=True
            ).to(DEVICE)

            # =================【核心修正区：官方配置的优化器】=================
            backbone_lr = 2e-5
            classifier_lr = 1e-4
            weight_decay = 0.01

            # 将 bias 和 LayerNorm 排除在权重衰减之外
            no_decay = ['bias', 'LayerNorm.weight']

            optimizer_grouped_parameters = [
                # 1. 预训练 Backbone 参数 (带权重衰减)
                {'params': [p for n, p in model.deberta.named_parameters() if not any(nd in n for nd in no_decay)],
                 'weight_decay': weight_decay, 'lr': backbone_lr},
                # 2. 预训练 Backbone 偏置/LayerNorm (无权重衰减)
                {'params': [p for n, p in model.deberta.named_parameters() if any(nd in n for nd in no_decay)],
                 'weight_decay': 0.0, 'lr': backbone_lr},
                # 3. 分类头权重 (带权重衰减，较高 LR)
                {'params': [p for n, p in model.classifier.named_parameters() if not any(nd in n for nd in no_decay)],
                 'weight_decay': weight_decay, 'lr': classifier_lr},
                # 4. 分类头偏置 (无权重衰减，较高 LR)
                {'params': [p for n, p in model.classifier.named_parameters() if any(nd in n for nd in no_decay)],
                 'weight_decay': 0.0, 'lr': classifier_lr}
            ]

            # SequenceClassification 模型通常包含一个 pooler 层，如果有，将其加入分类头组
            if hasattr(model, 'pooler'):
                optimizer_grouped_parameters.extend([
                    {'params': [p for n, p in model.pooler.named_parameters() if not any(nd in n for nd in no_decay)],
                     'weight_decay': weight_decay, 'lr': classifier_lr},
                    {'params': [p for n, p in model.pooler.named_parameters() if any(nd in n for nd in no_decay)],
                     'weight_decay': 0.0, 'lr': classifier_lr}
                ])

            # 显式使用官方建议的 eps=1e-6，增强数值稳定性
            optimizer = AdamW(optimizer_grouped_parameters, eps=1e-6)
            # ==============================================================

            total_steps = len(train_loader) * EPOCHS
            warmup_steps = int(0.1 * total_steps) # 10% 的 Warmup (必须保留)
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

            best_val_f1 = 0
            best_model_state = None

            # 6. 训练循环
            for epoch in range(EPOCHS):
                print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")
                train_loss = train_epoch(model, train_loader, optimizer, DEVICE, scheduler, class_weights)
                val_acc, val_f1, val_auc = eval_model(model, val_loader, DEVICE)

                print(f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_model_state = copy.deepcopy(model.state_dict())
                    print("⭐️ New best model saved!")

            # 7. 测试环节 (加载验证集上的最佳模型)
            if best_model_state:
                model.load_state_dict(best_model_state)

            print(f"\n🏁 FINAL TEST RESULTS FOR SEED {seed}")
            test_acc, test_f1, test_auc, test_precision, test_recall = eval_model(
                model, test_loader, DEVICE, include_class_metrics=True
            )

            print(f"Accuracy:  {test_acc:.4f}")
            print(f"Macro-F1:  {test_f1:.4f}")
            print(f"AUC:       {test_auc:.4f}")
            print(f"Macro-Precision: {test_precision:.4f}")
            print(f"Macro-Recall:    {test_recall:.4f}")

            # 记录本次种子结果
            all_test_acc.append(test_acc)
            all_test_f1.append(test_f1)
            all_test_auc.append(test_auc)
            all_test_precision.append(test_precision)
            all_test_recall.append(test_recall)

            # 8. 极致显存清理
            del model, optimizer, scheduler, train_loader, val_loader, test_loader
            if best_model_state:
                del best_model_state
            torch.cuda.empty_cache()
            gc.collect()

        # ================= 4. 统计显著性报告 =================
        mean_acc = np.mean(all_test_acc)
        std_acc = np.std(all_test_acc)
        mean_f1 = np.mean(all_test_f1)
        std_f1 = np.std(all_test_f1)
        mean_auc = np.mean(all_test_auc)
        std_auc = np.std(all_test_auc)

        print("\n" + "★"*60)
        print("📊 DEBERTA-V3 MULTI-SEED ROBUSTNESS RESULTS (5 SEEDS)")
        print("★"*60)
        print(f"Seeds tested:      {TEST_SEEDS}")
        print(f"Accuracy:          {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Macro-F1:          {mean_f1:.4f} ± {std_f1:.4f}")
        print(f"AUC-ROC:           {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"Macro-Precision:  {np.mean(all_test_precision):.4f} ± {np.std(all_test_precision):.4f}")
        print(f"Macro-Recall:     {np.mean(all_test_recall):.4f} ± {np.std(all_test_recall):.4f}")
        print("★"*60)
