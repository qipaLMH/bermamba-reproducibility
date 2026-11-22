"""Bermamba gossipcop offline experiment from notebook cell 24 (one-based)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")
# 禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_cosine_schedule_with_warmup
import pandas as pd
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
import warnings
import copy
import gc

# ========================
# 0. 超参数配置区 (基于 GossipCop 探针结果调整)
# ========================
REAL_PATH = DATA_DIR / "gossipcop" / "gossipcop_real.csv"
FAKE_PATH = DATA_DIR / "gossipcop" / "gossipcop_fake.csv"

MAX_LEN = 64        # 探针显示 99% 样本长度 < 31，64 已经绝对安全
BATCH_SIZE = 64     # MAX_LEN 减半，Batch Size 拉高以加速并平滑梯度
EPOCHS = 10         # 修改为 10 轮以充分挖掘模型上限
TEST_SEEDS = [42, 1234, 1314, 999, 2024]

# ========================
# 1. 基础组件 (物理真随机熵源与环境配置)
# ========================
from mamba_ssm import Mamba

warnings.filterwarnings("ignore")

# 离线物理真随机数源
class TRNGSource:
    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.ptr = 0
        self.buffer = np.fromfile(self.filepath, dtype=np.uint8)
        self.file_size = len(self.buffer)
        if not self.file_size:
            raise ValueError(f"Empty offline entropy file: {self.filepath}")
        print(f"Offline entropy source loaded: {self.file_size / 1024**2:.2f} MiB")

    def get_uniform(self, shape, device='cpu'):
        num = int(np.prod(shape))
        if num > self.file_size:
            raise ValueError(f"Entropy file is too small for a mask of shape {shape}")
        if self.ptr + num > self.file_size:
            self.ptr = 0
        data = self.buffer[self.ptr : self.ptr + num]
        self.ptr += num
        return torch.from_numpy((data.astype(np.float32) + 0.5) / 256.0).view(shape).to(device)

ENTROPY_PATH = Path(os.environ.get("BERMAMBA_ENTROPY_FILE", DATA_DIR / "offline_entropy.bin"))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DataAugmenter:
    def random_perturbation(self, text, p_del=0.15, p_swap=0.15):
        text = str(text); words = text.split()
        if len(words) < 4: return text
        if random.random() < 0.5:
            new_words = [w for w in words if random.random() > p_del]
            if len(new_words) > 2: words = new_words
        if len(words) >= 2 and random.random() < 0.5:
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]
        return " ".join(words)

# ========================
# 2. 损失函数 (SupConLoss + Weighted CE) & 对抗训练
# ========================
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        batch_size = features.shape[0]
        features = F.normalize(features, dim=1)
        similarity_matrix = torch.matmul(features, features.T) / self.temperature

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0)
        mask = mask * logits_mask

        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-6)
        loss = -mean_log_prob_pos
        loss = loss[mask.sum(1) > 0].mean()
        return loss if not torch.isnan(loss) else torch.tensor(0.0, device=device)

class AWP:
    def __init__(self, model, optimizer, adv_lr=1e-3, adv_eps=1e-3):
        self.model = model
        self.optimizer = optimizer
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup = {}

    def attack_step(self):
        e = 1e-6
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None and self.adv_lr > 0:
                norm1 = torch.norm(param.grad)
                norm2 = torch.norm(param.data.detach())
                if norm1 != 0 and not torch.isnan(norm1):
                    r_at = self.adv_lr * param.grad / (norm1 + e) * (norm2 + e)
                    self.backup[name] = param.data.clone()
                    param.data.add_(r_at)
                    param.data = torch.min(torch.max(param.data, self.backup[name] - self.adv_eps), self.backup[name] + self.adv_eps)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}

# ========================
# 3. KAN 决策头与特征对接器
# ========================
class RBFKANLayer(nn.Module):
    def __init__(self, in_features, out_features, grid_size=5):
        super().__init__()
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.grid = nn.Parameter(torch.linspace(-2, 2, grid_size), requires_grad=False)
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size))
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)
        nn.init.normal_(self.spline_weight, std=0.1)

    def forward(self, x):
        base_out = F.linear(F.silu(x), self.base_weight)
        x_expanded = x.unsqueeze(-1)
        rbf = torch.exp(- (x_expanded - self.grid)**2)
        spline_out = torch.einsum('big,oig->bo', rbf, self.spline_weight)
        return base_out + spline_out

class MultiPrototypeDecoupler(nn.Module):
    def __init__(self, hidden_dim=768, num_prototypes=4, num_heads=8):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.projection = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

    def forward(self, text_features, attention_mask):
        batch_size = text_features.size(0)
        protos = self.prototypes.unsqueeze(0).expand(batch_size, -1, -1)
        key_padding_mask = (attention_mask == 0)

        attn_output, _ = self.cross_attention(query=protos, key=text_features, value=text_features, key_padding_mask=key_padding_mask)
        proto_context = torch.mean(attn_output, dim=1)

        mask_expanded = attention_mask.unsqueeze(-1).float()
        text_masked = text_features * mask_expanded
        text_masked_for_max = text_masked.masked_fill(mask_expanded == 0, -1e9)
        max_pool = torch.max(text_masked_for_max, dim=1)[0]

        sum_embeddings = torch.sum(text_masked, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        avg_pool = sum_embeddings / sum_mask

        combined = torch.cat([proto_context, max_pool, avg_pool], dim=1)
        return self.projection(combined)

# ========================
# 4. 模型架构
# ========================
class BiDirectionalMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.bwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        f_out = self.fwd(x)
        b_out = torch.flip(self.bwd(torch.flip(x, dims=[1])), dims=[1])
        cat_out = torch.cat([f_out, b_out], dim=-1)
        return F.silu(self.gate(cat_out)) * self.fusion(cat_out)

class BidirectionalMambaBertLayer(nn.Module):
    def __init__(self, d_model=768, trng=None):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model//2), nn.GELU(), nn.Linear(d_model//2, d_model), nn.Dropout(0.1))
        self.bi_mamba = BiDirectionalMambaBlock(d_model)
        self.ln = nn.LayerNorm(d_model)
        self.trng = trng
        self.dropout_rate = 0.1

    def forward(self, hidden_states, *args, **kwargs):
        residual = hidden_states
        out = self.bi_mamba(self.adapter(hidden_states))

        if self.training and self.trng:
            mask = (self.trng.get_uniform(out.shape, out.device) > self.dropout_rate).float()
            out = out * mask / (1.0 - self.dropout_rate)
        elif self.training:
            out = F.dropout(out, p=self.dropout_rate, training=True)

        return (self.ln(out + residual),)

class BERT_MAMBA_ADV(nn.Module):
    def __init__(self, trng=None):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True)
        for idx in range(6, 12):
            self.bert.encoder.layer[idx] = BidirectionalMambaBertLayer(d_model=768, trng=trng)

        self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4)
        self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)

    def forward(self, input_ids=None, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        decoupled_feats = self.enhancer(last_hidden_state, attention_mask)
        logits = self.classifier(decoupled_feats)
        return logits, decoupled_feats

# ========================
# 5. 数据处理 (加入清洗与适配策略)
# ========================
def clean_text(text):
    """【防泄露核心】提前清洗所有特征词"""
    text = str(text)
    text = re.sub(r'^\(?[a-zA-Z\s]+\)?\s*-\s*', '', text)
    text = re.sub(r'^[A-Z\s]+:\s*', '', text)
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_data():
    print("📂 Loading GossipCop Data and Applying Anti-Leakage Filters...")
    df_real = pd.read_csv(REAL_PATH)
    df_fake = pd.read_csv(FAKE_PATH)

    # 统一列名
    for d in [df_real, df_fake]:
        if 'title' not in d.columns:
            possible_cols = [c for c in d.columns if 'title' in c.lower()]
            if possible_cols:
                d.rename(columns={possible_cols[0]: 'title'}, inplace=True)

    df_real = df_real[['title']].dropna()
    df_fake = df_fake[['title']].dropna()
    df_real['label'] = 0
    df_fake['label'] = 1

    df = pd.concat([df_real, df_fake])
    df['title'] = df['title'].apply(clean_text)
    df = df[df['title'].str.len() > 5]
    df = df.drop_duplicates(subset=['title']).reset_index(drop=True)
    return df

def process_split_data(df, random_seed):
    # 切分: 80% Train, 10% Val, 10% Test
    train_df, temp = train_test_split(df, test_size=0.2, random_state=random_seed, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=random_seed, stratify=temp['label'])

    # 核心修改：数据增强次数改为 2。
    # 原假新闻约占20%。增强2次后，假新闻总量为原来的3倍，完美平衡总数据
    aug = DataAugmenter()
    fake_train = train_df[train_df['label']==1].copy() # 针对较少的假新闻(1)进行增强

    augmented_fakes = []
    for _ in range(2):
        temp_aug = fake_train.copy()
        temp_aug['title'] = temp_aug['title'].apply(lambda x: aug.random_perturbation(x))
        augmented_fakes.append(temp_aug)

    train_df = pd.concat([train_df] + augmented_fakes, ignore_index=True).drop_duplicates(subset=['title']).sample(frac=1, random_state=random_seed)

    n_fake = len(train_df[train_df['label']==1])
    n_real = len(train_df[train_df['label']==0])
    n_total = len(train_df)
    weight_real = n_total / (2 * n_real) if n_real > 0 else 1.0
    weight_fake = n_total / (2 * n_fake) if n_fake > 0 else 1.0
    class_weights = torch.tensor([weight_real, weight_fake], dtype=torch.float32)

    return train_df, val_df, test_df, class_weights

class NewsDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df['title'].tolist()
        self.labels = df['label'].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer.encode_plus(text, max_length=self.max_len, padding='max_length', truncation=True)
        return {
            'input_ids': torch.tensor(enc['input_ids']),
            'attention_mask': torch.tensor(enc['attention_mask']),
            'label': torch.tensor(self.labels[idx])
        }

# ========================
# 6. 训练与评估逻辑
# ========================
def evaluate(model, loader, device, print_report=False):
    model.eval()
    preds, targets, raw_preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask, y = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['label'].to(device)
            with torch.cuda.amp.autocast():
                out, _ = model(ids, mask)
            probs = torch.softmax(out, dim=1)[:, 1]
            raw_preds.extend(probs.cpu().numpy())
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            targets.extend(y.cpu().numpy())

    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average='macro')
    auc = 0.0
    try:
        auc = roc_auc_score(targets, raw_preds)
    except:
        pass

    if print_report:
        print("\n" + "="*40)
        print(f"🏆 Final Macro-F1: {f1:.4f} | Accuracy: {acc:.4f}")
        print(classification_report(targets, preds, target_names=['Real', 'Fake'], digits=4))
        print(f"🌟 AUC-ROC Score: {auc:.4f}")
        print("="*40)

    return acc, f1, auc

def train_model(model, train_loader, val_loader, class_weights, epochs, save_path):
    device = next(model.parameters()).device
    scaler = torch.cuda.amp.GradScaler()

    criterion_ce = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
    criterion_scl = SupConLoss(temperature=0.1).to(device)
    lambda_scl = 0.1

    awp = AWP(model, optimizer=None, adv_lr=1e-3, adv_eps=1e-3)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    awp.optimizer = optimizer

    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1*total_steps), num_training_steps=total_steps, num_cycles=0.5)

    best_f1 = -float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        use_awp = epoch >= 2  # 10轮训练下，前2轮Warm-up后开启对抗，保证初始化块充分稳定

        loop = tqdm(train_loader, desc=f"Ep {epoch+1}/{epochs}", leave=False)
        for batch in loop:
            ids, mask, y = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['label'].to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                logits, features = model(ids, mask)
                loss_ce = criterion_ce(logits, y)
                loss_scl = criterion_scl(features, y)
                loss = loss_ce + lambda_scl * loss_scl

            scaler.scale(loss).backward()

            if use_awp:
                awp.attack_step()
                with torch.cuda.amp.autocast():
                    logits_adv, features_adv = model(ids, mask)
                    loss_ce_adv = criterion_ce(logits_adv, y)
                    loss_scl_adv = criterion_scl(features_adv, y)
                    loss_awp = loss_ce_adv + lambda_scl * loss_scl_adv
                scaler.scale(loss_awp).backward()
                awp.restore()

            scaler.step(optimizer); scaler.update(); scheduler.step()
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        _, val_f1, _ = evaluate(model, val_loader, device)
        print(f"✅ Ep {epoch+1} | Avg Loss: {total_loss/len(train_loader):.4f} | Val Macro-F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            print("⭐️ New best model saved!")

    return model

# ========================
# 7. 主执行逻辑 (多种子检验)
# ========================
if __name__ == "__main__":
    run_dir = OUTPUT_DIR / "bermamba_gossipcop_offline"
    run_dir.mkdir(parents=True, exist_ok=True)
    trng_source = TRNGSource(ENTROPY_PATH)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    # 提前在循环外部载入数据，避免重复读取硬盘
    df_full = load_data()

    all_test_acc = []
    all_test_f1 = []
    all_test_auc = []

    for seed in TEST_SEEDS:
        print("\n" + "🔥"*30)
        print(f"🔥 STARTING GOSSIPCOP EXPERIMENT WITH SEED: {seed}")
        print("🔥"*30)

        # 1. 重置全局随机种子
        set_seed(seed)

        # 2. 获取针对该种子切分并增强后的数据
        train_df, val_df, test_df, class_weights = process_split_data(df_full, random_seed=seed)
        print(f"Data Split -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

        # 3. 构造 Loader (结合探测得出的 MAX_LEN=64 与加速的 BATCH_SIZE=64)
        train_dl = DataLoader(NewsDataset(train_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_dl = DataLoader(NewsDataset(val_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)
        test_dl = DataLoader(NewsDataset(test_df, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=False)

        # 4. 初始化模型
        print(f"🏗️ Initializing BerMamba Model for Seed {seed}...")
        model = BERT_MAMBA_ADV(trng=trng_source).to(device)

        # 5. 训练模型
        model_save_path = run_dir / f'best_bermamba_gossipcop_seed_{seed}.pth'
        train_model(model, train_dl, val_dl, class_weights, epochs=EPOCHS, save_path=model_save_path)

        # 6. 测试环节
        print(f"\n🏁 FINAL TEST RESULTS FOR SEED {seed}:")
        model.load_state_dict(torch.load(model_save_path, map_location=device, weights_only=True))
        test_acc, test_f1, test_auc = evaluate(model, test_dl, device, print_report=True)

        all_test_acc.append(test_acc)
        all_test_f1.append(test_f1)
        all_test_auc.append(test_auc)

        # 7. 极致显存清理
        del model, train_dl, val_dl, test_dl
        torch.cuda.empty_cache()
        gc.collect()

    # ========================
    # 8. 统计显著性报告
    # ========================
    mean_acc = np.mean(all_test_acc)
    std_acc = np.std(all_test_acc)
    mean_f1 = np.mean(all_test_f1)
    std_f1 = np.std(all_test_f1)
    mean_auc = np.mean(all_test_auc)
    std_auc = np.std(all_test_auc)

    print("\n" + "★"*60)
    print("📊 BERMAMBA STATISTICAL SIGNIFICANCE RESULTS (5 SEEDS) - GOSSIPCOP")
    print("★"*60)
    print(f"Seeds tested:      {TEST_SEEDS}")
    print(f"Accuracy:          {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Macro-F1:          {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"AUC-ROC:           {mean_auc:.4f} ± {std_auc:.4f}")
    print("★"*60)
