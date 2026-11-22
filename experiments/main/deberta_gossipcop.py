"""Deberta gossipcop experiment from notebook cell 30 (one-based)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import warnings
import time
import copy # 用于深拷贝模型参数

# ================= Configuration =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using Device: {DEVICE}")

# 【修改点1】GossipCop 数据路径
REAL_PATH = DATA_DIR / "gossipcop" / "gossipcop_real.csv"
FAKE_PATH = DATA_DIR / "gossipcop" / "gossipcop_fake.csv"

MODEL_NAME = os.environ.get("BERMAMBA_DEBERTA_MODEL", "microsoft/deberta-v3-base")
BATCH_SIZE = 16
MAX_LEN = 128
EPOCHS = 5
LEARNING_RATE = 2e-5
SEED = 42

warnings.filterwarnings("ignore")

# ================= 1. Data Loading =================
def load_data():
    print("📂 Loading GossipCop Data...")
    try:
        df_real = pd.read_csv(REAL_PATH)
        df_fake = pd.read_csv(FAKE_PATH)

        # 自动重命名标题列
        if 'title' not in df_real.columns:
            possible_cols = [c for c in df_real.columns if 'title' in c.lower()]
            if possible_cols:
                df_real.rename(columns={possible_cols[0]: 'title'}, inplace=True)
                df_fake.rename(columns={possible_cols[0]: 'title'}, inplace=True)

        df_real = df_real[['title']].dropna()
        df_fake = df_fake[['title']].dropna()

        df_real['label'] = 0
        df_fake['label'] = 1

        # 合并
        df = pd.concat([df_real, df_fake])

        # 【关键防泄露：全局去重】
        # GossipCop 重复样本较多，必须在切分前去重
        initial_len = len(df)
        df = df.drop_duplicates(subset=['title'])
        print(f"   Dropped {initial_len - len(df)} duplicate samples.")

        # 打乱
        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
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
            return_token_type_ids=False,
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
def train_epoch(model, data_loader, optimizer, device, scheduler, epoch_idx):
    model = model.train()
    losses = []
    total_batches = len(data_loader)

    for i, d in enumerate(data_loader):
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        losses.append(loss.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # 【日志优化】GossipCop 数据多，每 200 个 Batch 打印一次
        if (i + 1) % 200 == 0:
            print(f"   [Epoch {epoch_idx+1}] Batch {i+1}/{total_batches} | Loss: {loss.item():.4f}")

    return np.mean(losses)

def eval_model(model, data_loader, device, desc="Eval"):
    model = model.eval()
    predictions = []
    prediction_probs = []
    real_values = []

    print(f"   {desc}...", end="\r")

    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            predictions.extend(preds.cpu().tolist())
            prediction_probs.extend(probs[:, 1].cpu().tolist())
            real_values.extend(labels.cpu().tolist())

    acc = accuracy_score(real_values, predictions)
    f1_w = f1_score(real_values, predictions, average='weighted')
    try:
        auc = roc_auc_score(real_values, prediction_probs)
    except:
        auc = 0.5

    return acc, f1_w, auc

# ================= 3. Main =================
if __name__ == '__main__':
    df = load_data()
    if df is not None:
        print(f"\n🔄 Splitting Data (8:1:1 Strategy)...")

        # 【核心防泄露逻辑】
        # 1. 先切出 10% Test (完全封存，训练不可见)
        df_temp, df_test = train_test_split(df, test_size=0.1, random_state=SEED, stratify=df['label'])

        # 2. 再从剩下 90% 中切出 1/9 (即总量的 10%) 作为 Val
        # 剩下的 80% 作为 Train
        df_train, df_val = train_test_split(df_temp, test_size=1/9, random_state=SEED, stratify=df_temp['label'])

        print(f"📊 Dataset Stats:")
        print(f"   Total Samples: {len(df)}")
        print(f"   Train (80%): {len(df_train)}")
        print(f"   Val   (10%): {len(df_val)} (For Model Selection)")
        print(f"   Test  (10%): {len(df_test)} (For Final Evaluation)")
        print("-" * 30)

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        train_ds = TitleDataset(df_train.title.values, df_train.label.values, tokenizer, MAX_LEN)
        val_ds = TitleDataset(df_val.title.values, df_val.label.values, tokenizer, MAX_LEN)
        test_ds = TitleDataset(df_test.title.values, df_test.label.values, tokenizer, MAX_LEN)

        # num_workers=2 在 Kaggle 上通常比较稳，如果报错改为 0
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        print(f"🤖 Initializing {MODEL_NAME}...")
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, weights_only=True)
        model = model.to(DEVICE)

        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

        total_steps = len(train_loader) * EPOCHS
        scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

        # 最佳模型追踪
        best_val_f1 = 0
        best_model_state = None

        print("\n🔥 Start Training DeBERTa-V3 on GossipCop...")
        start_time = time.time()

        for epoch in range(EPOCHS):
            print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")

            train_loss = train_epoch(model, train_loader, optimizer, DEVICE, scheduler, epoch)
            print(f"   >> Avg Train Loss: {train_loss:.4f}")

            # 【防泄露点】：只在 Val 上评估并选模型
            val_acc, val_f1, val_auc = eval_model(model, val_loader, DEVICE, desc="Validating")
            print(f"   >> Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = copy.deepcopy(model.state_dict())
                print("   ✅ New Best Model Found (based on Val F1)!")

        print("\n" + "="*30)
        print("🧪 Final Testing on Unseen Data (Strict 8:1:1)...")

        # 加载最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print("   Loaded Best Model Weights.")

        # 【最终评估】：只在这一步接触测试集
        test_acc, test_f1, test_auc = eval_model(model, test_loader, DEVICE, desc="Testing")

        total_time = time.time() - start_time
        print("\n🏆 Final DeBERTa-V3 Baseline Results (GossipCop):")
        print(f"Total Time: {total_time/60:.2f} mins")
        print(f"Test Accuracy: {test_acc:.4f}")
        print(f"Test Weighted F1: {test_f1:.4f}")
        print(f"Test AUC: {test_auc:.4f}")
        print("="*30)
