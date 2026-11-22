"""Data efficiency from cell 9 of the source notebook (one-based)."""

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")

import os
# 禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_cosine_schedule_with_warmup
import pandas as pd
import numpy as np
import random
import copy
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ========================
# 1. 基础组件 (量子源与环境)
# ========================
try:
    from mamba_ssm import Mamba
    print(f"✓ Mamba-ssm imported successfully. (Torch: {torch.__version__})")
except ImportError:
    print("❌ Error: mamba-ssm not found.")
    sys.exit(1)

# [关键恢复] 量子随机源类
class QuantumSource:
    def __init__(self, filepath):
        self.filepath = filepath
        self.buffer = None
        self.ptr = 0
        self.file_size = 0
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    self.buffer = np.frombuffer(f.read(), dtype=np.uint8)
                self.file_size = len(self.buffer)
                print(f"⚛️ Quantum Source Loaded: {self.file_size / 1024 / 1024:.2f} MB")
            except:
                self.buffer = None
                print("⚠️ Warning: Failed to load Quantum Source.")

    def get_uniform(self, shape, device='cpu'):
        if self.buffer is None or not self.file_size:
            raise RuntimeError(f"Could not load offline entropy: {self.filepath}")
        num = int(np.prod(shape))
        if num > self.file_size:
            raise ValueError(f"Entropy file is too small for mask shape {shape}")
        if self.ptr + num > self.file_size:
            self.ptr = 0
        data = self.buffer[self.ptr : self.ptr + num]
        self.ptr += num
        return torch.from_numpy((data.astype(np.float32) + 0.5) / 256.0).view(shape).to(device)

# 初始化量子源
QRNG_PATH = Path(os.environ.get("BERMAMBA_ENTROPY_FILE", DATA_DIR / "offline_entropy.bin"))

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)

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
# 2. 损失函数 & 对抗训练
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
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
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
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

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
# 4. 模型架构 (BerMamba)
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

class QuantumMambaBertLayer(nn.Module):
    def __init__(self, d_model=768, qrng=None):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model//2), nn.GELU(), nn.Linear(d_model//2, d_model), nn.Dropout(0.1))
        self.bi_mamba = BiDirectionalMambaBlock(d_model)
        self.ln = nn.LayerNorm(d_model)
        self.qrng = qrng
        self.dropout_rate = 0.1

    def forward(self, hidden_states, *args, **kwargs):
        residual = hidden_states
        out = self.bi_mamba(self.adapter(hidden_states))

        if self.training and self.qrng:
            mask = (self.qrng.get_uniform(out.shape, out.device) > self.dropout_rate).float()
            out = out * mask / (1.0 - self.dropout_rate)
        elif self.training:
            out = F.dropout(out, p=self.dropout_rate, training=True)

        return (self.ln(out + residual),)

class BERT_MAMBA_ADV(nn.Module):
    def __init__(self, qrng):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True)
        for idx in range(6, 12):
            self.bert.encoder.layer[idx] = QuantumMambaBertLayer(d_model=768, qrng=qrng)
        self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4)
        self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)

    def forward(self, input_ids=None, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        decoupled_feats = self.enhancer(outputs.last_hidden_state, attention_mask)
        logits = self.classifier(decoupled_feats)
        return logits, decoupled_feats

# ========================
# 5. 数据处理
# ========================
def load_base_data():
    """ 仅加载并切分基础数据，避免提前混入数据增强 """
    real_path = DATA_DIR / "politifact" / "politifact_real.csv"
    fake_path = DATA_DIR / "politifact" / "politifact_fake.csv"

    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        train_df = pd.DataFrame({'title': ['Real']*50+['Fake']*50, 'label': [1]*50+[0]*50})
        return train_df, train_df.copy(), train_df.copy()

    print(f"📂 Loading PolitiFact Data...")
    real_df = pd.read_csv(real_path)[['title']].dropna().copy(); real_df['label'] = 1
    fake_df = pd.read_csv(fake_path)[['title']].dropna().copy(); fake_df['label'] = 0
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df.drop_duplicates(subset=['title'], inplace=True)

    train_df, temp = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['label'])
    return train_df, val_df, test_df

def augment_and_weight(train_subset):
    """ 对传入的训练集子集进行增强，并计算类别权重 """
    aug = DataAugmenter()
    fake_train = train_subset[train_subset['label']==0].copy()
    augmented_fakes = []

    for _ in range(4):
        temp_aug = fake_train.copy()
        temp_aug['title'] = temp_aug['title'].apply(lambda x: aug.random_perturbation(x))
        augmented_fakes.append(temp_aug)

    final_train = pd.concat([train_subset] + augmented_fakes, ignore_index=True).drop_duplicates(subset=['title']).sample(frac=1)

    n_fake = len(final_train[final_train['label']==0])
    n_real = len(final_train[final_train['label']==1])
    n_total = len(final_train)

    weight_fake = n_total / (2 * n_fake) if n_fake > 0 else 1.0
    weight_real = n_total / (2 * n_real) if n_real > 0 else 1.0
    class_weights = torch.tensor([weight_fake, weight_real], dtype=torch.float32)
    return final_train, class_weights

class NewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df['title'].tolist(); self.labels = df['label'].tolist(); self.tokenizer = tokenizer
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer.encode_plus(str(self.texts[idx]), max_length=128, padding='max_length', truncation=True)
        return {'input_ids': torch.tensor(enc['input_ids']), 'attention_mask': torch.tensor(enc['attention_mask']), 'label': torch.tensor(self.labels[idx])}

# ========================
# 6. 训练与测试辅助函数
# ========================
def evaluate_val(model, loader, device):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            ids, mask, y = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['label'].to(device)
            with torch.cuda.amp.autocast():
                out, _ = model(ids, mask)
            preds.extend(torch.argmax(out, dim=1).cpu().numpy())
            targets.extend(y.cpu().numpy())
    return f1_score(targets, preds, average='weighted')

def test_evaluation(model, test_loader, device):
    model.eval()
    raw_preds, true_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            out, _ = model(ids, mask)
            probs = torch.softmax(out, dim=1)[:, 1]
            raw_preds.extend(probs.cpu().numpy())
            true_labels.extend(batch['label'].cpu().numpy())

    final_preds = [1 if x > 0.5 else 0 for x in raw_preds]

    auc = roc_auc_score(true_labels, raw_preds)
    wf1 = f1_score(true_labels, final_preds, average='weighted')

    print("\n" + "="*40)
    print(classification_report(true_labels, final_preds, target_names=['Fake', 'Real'], digits=4))
    print(f"🌟 AUC-ROC Score: {auc:.4f} | Weighted F1: {wf1:.4f}")
    print("="*40)

    return wf1, auc

def train_model(model, train_loader, val_loader, class_weights, model_save_path, epochs=10):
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

    best_f1 = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        use_awp = epoch >= 2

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
                    loss_awp = criterion_ce(logits_adv, y) + lambda_scl * criterion_scl(features_adv, y)
                scaler.scale(loss_awp).backward()
                awp.restore()

            scaler.step(optimizer); scaler.update(); scheduler.step()
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        val_f1 = evaluate_val(model, val_loader, device)
        print(f"✅ Ep {epoch+1} | Avg Loss: {total_loss/len(train_loader):.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), model_save_path)

    return model

# ========================
# 7. 绘图函数 (数据高效性)
# ========================
def plot_data_efficiency(results_df):
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.linewidth'] = 1.2

    fig, ax = plt.subplots(figsize=(8, 6))

    fractions = [float(x.strip('%')) for x in results_df['Data Fraction']]
    f1_scores = results_df['Weighted F1'].values

    ax.plot(fractions, f1_scores, marker='D', markersize=8, color='#d62728', linewidth=3, label='BerMamba (Ours)')
    ax.fill_between(fractions, 0.70, f1_scores, color='#d62728', alpha=0.1)

    ax.set_title('Data Efficiency Analysis (Low-Resource Robustness)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Percentage of Training Data Used (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Test Weighted F1 Score', fontsize=12, fontweight='bold')

    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{int(x)}%" for x in fractions])
    ax.set_ylim(0.70, 0.95)
    ax.grid(True, linestyle=':', alpha=0.6)

    # Annotate peak
    peak_idx = len(fractions) - 1
    ax.annotate(f'Peak: {f1_scores[peak_idx]:.4f}',
                xy=(fractions[peak_idx], f1_scores[peak_idx]),
                xytext=(fractions[peak_idx]-10, f1_scores[peak_idx]+0.02),
                arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5),
                fontweight='bold', color='#d62728')

    plt.legend(loc='lower right', fontsize=11, frameon=True, shadow=True)
    plt.tight_layout()
    plt.savefig(RUN_DIR / "data_efficiency_curve.png", dpi=300)
    print("📊 Data Efficiency Curve saved as 'data_efficiency_curve.png'")


# ========================
# 8. 主执行逻辑 (包含自动下采样的实验二)
# ========================
RUN_DIR = OUTPUT_ROOT / "ablation" / "data_efficiency"


if __name__ == "__main__":
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    qrng = QuantumSource(QRNG_PATH)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. 加载基础数据 (尚未进行增强，以便进行准确的切分)
    full_train_df, val_df, test_df = load_base_data()
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)

    # 验证集和测试集在所有比例下保持严格一致
    val_dl = DataLoader(NewsDataset(val_df, tokenizer), batch_size=32, shuffle=False)
    test_dl = DataLoader(NewsDataset(test_df, tokenizer), batch_size=32, shuffle=False)

    # 🌟 实验二：数据比例梯度设置
    data_fractions = [0.1, 0.2, 0.5, 1.0]
    experiment_results = []

    for frac in data_fractions:
        print(f"\n" + "★"*60)
        print(f"🚀 Running Data Efficiency Experiment: {int(frac*100)}% of Training Data")
        print("★"*60)

        # --- 数据下采样 ---
        if frac < 1.0:
            train_subset, _ = train_test_split(full_train_df, train_size=frac, stratify=full_train_df['label'], random_state=42)
        else:
            train_subset = full_train_df.copy()

        print(f"Subsampled Training size: {len(train_subset)} (from {len(full_train_df)})")

        # --- 对下采样后的数据独立进行数据增强 ---
        aug_train_df, class_weights = augment_and_weight(train_subset)
        train_dl = DataLoader(NewsDataset(aug_train_df, tokenizer), batch_size=32, shuffle=True, num_workers=2)

        # --- 初始化全新模型 ---
        print(f"🏗️ Initializing fresh BerMamba model for {int(frac*100)}% data...")
        model = BERT_MAMBA_ADV(qrng=qrng).to(device)
        model_save_path = RUN_DIR / f'best_model_politifact_{int(frac*100)}.pth'

        # --- 训练 ---
        train_model(model, train_dl, val_dl, class_weights, model_save_path, epochs=10)

        # --- 评估 ---
        print(f"\n🏁 Final Evaluation for {int(frac*100)}% Data:")
        model.load_state_dict(torch.load(model_save_path, map_location=device, weights_only=True))
        wf1, auc = test_evaluation(model, test_dl, device)

        # --- 记录结果 ---
        experiment_results.append({
            'Data Fraction': f"{int(frac*100)}%",
            'Train Samples (Before Aug)': len(train_subset),
            'AUC': auc,
            'Weighted F1': wf1
        })

    # --- 最终汇总 ---
    print("\n" + "🏆"*20)
    print(" DATA EFFICIENCY EXPERIMENT SUMMARY ")
    print("🏆"*20)
    results_df = pd.DataFrame(experiment_results)
    print(results_df.to_string(index=False))

    # --- 绘制并保存曲线图 ---
    plot_data_efficiency(results_df)
