"""BerMamba 五种子复跑。可直接粘贴到已经完成 Mamba 环境安装的 Kaggle cell。"""

from contextlib import contextmanager, nullcontext
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import traceback


OUTPUT_ROOT = Path('/kaggle/working/bermamba_five_seed_rerun_4_42_999_1314_2024')
# 默认全跑。分 Kaggle 会话执行时，可在这里指定组名；保留 working 目录及完成记录。
RUN_GROUPS = ('main_weights', 'mask_comparison', 'bridge_width', 'mamba1_vs_mamba2',
              'tail_depth', 'gossipcop')

MAIN_SEEDS = (4, 42, 999, 1314, 2024)
MASK_SEEDS = (42, 2024, 1314, 999, 4)
NOTEBOOK_CONTROL_SEEDS = (42, 4, 1314, 999, 2024)

POLITIFACT_FILES = (Path('/kaggle/input/politifact/politifact_real.csv'),
                    Path('/kaggle/input/politifact/politifact_fake.csv'))
GOSSIPCOP_FILES = (Path('/kaggle/input/realgossipcop/gossipcop_real.csv'),
                   Path('/kaggle/input/fakegossipcop/gossipcop_fake.csv'))
ENTROPY_FILE = Path('/kaggle/input/quantum/offline_entropy.bin')

# 完整的原实验代码嵌在下方。执行每段时使用各自的命名空间和输出目录。
MAIN_SOURCE = r"""import os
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
import re
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings

# ========================
# 1. 基础组件 (物理真随机熵源与环境配置)
# ========================
try:
    from mamba_ssm import Mamba
    print(f"✓ Mamba-ssm imported successfully. (Torch: {torch.__version__})")
except ImportError:
    print("❌ Error: mamba-ssm not found.")
    sys.exit(1)

warnings.filterwarnings("ignore")

# 离线物理真随机数源 
class TRNGSource:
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
                print(f"⚛️ TRNG Source Loaded: {self.file_size / 1024 / 1024:.2f} MB")
            except:
                self.buffer = None
                print("⚠️ Warning: Failed to load TRNG Source.")
    
    def get_uniform(self, shape, device='cpu'):
        if self.buffer is None:
            # 容错机制：如果没有读取到文件，退化为标准伪随机
            return torch.rand(shape, device=device)
        num = np.prod(shape)
        if self.ptr + num > self.file_size:
            self.ptr = 0
        data = self.buffer[self.ptr : self.ptr + num]
        self.ptr += num
        # 将 uint8 [0, 255] 映射到 float [0.0, 1.0]
        return torch.from_numpy((data.astype(np.float32) + 0.5) / 256.0).view(shape).to(device)

# 初始化 TRNG 源 
ENTROPY_PATH = '/kaggle/input/quantum/offline_entropy.bin' 
trng_source = TRNGSource(ENTROPY_PATH)
if trng_source.buffer is None or trng_source.file_size < 32 * 128 * 768:
    raise RuntimeError(f"Cannot read enough bytes from the configured entropy file {ENTROPY_PATH}")

# 设置标准随机种子 (在统计显著性实验中，每次循环都会调用此函数重置环境)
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
    def __init__(self, hidden_dim=768, num_prototypes=4, num_heads=8, use_cue_bias=False):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))
        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.projection = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.cue_bias = nn.Parameter(torch.zeros(num_prototypes, 3)) if use_cue_bias else None
        
    def forward(self, text_features, attention_mask, cues=None):
        batch_size = text_features.size(0)
        protos = self.prototypes.unsqueeze(0).expand(batch_size, -1, -1)
        key_padding_mask = (attention_mask == 0)
        
        if self.cue_bias is None or cues is None:
            attn_output, _ = self.cross_attention(
                query=protos, key=text_features, value=text_features, key_padding_mask=key_padding_mask
            )
        else:
            # Per prototype/key bias for negation, attribution, and quantities.
            # Supply one additive mask so padding is still forbidden on every head.
            bias = torch.einsum('qf,btf->bqt', self.cue_bias.tanh(), cues.to(self.cue_bias.dtype))
            if text_features.is_cuda and torch.is_autocast_enabled():
                bias = bias.to(torch.get_autocast_gpu_dtype())
            else:
                bias = bias.to(text_features.dtype)
            bias = bias.masked_fill(key_padding_mask[:, None, :], float('-inf'))
            bias = bias.repeat_interleave(self.cross_attention.num_heads, dim=0)
            attn_output, _ = self.cross_attention(query=protos, key=text_features, value=text_features, attn_mask=bias)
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
    def __init__(self, trng=None, use_cue_bias=False):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        # 6+6 模式: 替换 BERT 的后 6 层
        for idx in range(6, 12): 
            self.bert.encoder.layer[idx] = BidirectionalMambaBertLayer(d_model=768, trng=trng)
        
        self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4, use_cue_bias=use_cue_bias)
        self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)

    def forward(self, input_ids=None, attention_mask=None, cues=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        decoupled_feats = self.enhancer(last_hidden_state, attention_mask, cues)
        logits = self.classifier(decoupled_feats)
        return logits, decoupled_feats

# ========================
# 5. 数据处理
# ========================
def load_and_process_data(random_seed):
    real_path = '/kaggle/input/politifact/politifact_real.csv'
    fake_path = '/kaggle/input/politifact/politifact_fake.csv'
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        raise FileNotFoundError(f'Attach both original Kaggle inputs: {real_path} and {fake_path}')

    print(f"📂 Loading PolitiFact Data (Seed {random_seed})...")
    real_df = pd.read_csv(real_path)[['title']].dropna().copy(); real_df['label'] = 1
    fake_df = pd.read_csv(fake_path)[['title']].dropna().copy(); fake_df['label'] = 0
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df.drop_duplicates(subset=['title'], inplace=True)
    
    train_df, temp = train_test_split(df, test_size=0.2, random_state=random_seed, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=random_seed, stratify=temp['label'])
    original_train = train_df.copy()
    
    aug = DataAugmenter()
    fake_train = train_df[train_df['label']==0].copy()
    augmented_fakes = []
    
    for _ in range(4): 
        temp_aug = fake_train.copy()
        temp_aug['title'] = temp_aug['title'].apply(lambda x: aug.random_perturbation(x))
        augmented_fakes.append(temp_aug)
        
    train_df = pd.concat([train_df] + augmented_fakes, ignore_index=True).drop_duplicates(subset=['title']).sample(frac=1, random_state=random_seed)
    
    n_fake = len(train_df[train_df['label']==0])
    n_real = len(train_df[train_df['label']==1])
    n_total = len(train_df)
    weight_fake = n_total / (2 * n_fake)
    weight_real = n_total / (2 * n_real)
    class_weights = torch.tensor([weight_fake, weight_real], dtype=torch.float32)
    
    return train_df, val_df, test_df, class_weights, original_train

class NewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df['title'].tolist()
        self.labels = df['label'].tolist()
        self.tokenizer = tokenizer
        
    def __len__(self): return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer.encode_plus(text, max_length=128, padding='max_length', truncation=True)
        return {
            'input_ids': torch.tensor(enc['input_ids']), 
            'attention_mask': torch.tensor(enc['attention_mask']), 
            'label': torch.tensor(self.labels[idx])
        }


MAX_LENGTH = 128
NEGATIVE_FORMS = {
    "isn't": 'is not', "aren't": 'are not', "wasn't": 'was not', "weren't": 'were not',
    "don't": 'do not', "doesn't": 'does not', "didn't": 'did not',
    "hasn't": 'has not', "haven't": 'have not', "hadn't": 'had not',
    "couldn't": 'could not', "wouldn't": 'would not', "shouldn't": 'should not',
    "won't": 'will not', "can't": 'cannot', "mustn't": 'must not',
}
CONTRACTION = re.compile(
    r'(?<![\w#@/])(?:' + '|'.join(re.escape(word).replace("'", "['’]") for word in NEGATIVE_FORMS)
    + r')(?![\w/])', re.IGNORECASE,
)
QUOTE_DELIMITER = re.compile(r'''["“”«»]|(?<!\w)['‘’]|['‘’](?!\w)''')
QUESTION_START = re.compile(
    r'^\s*(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should|who|what|when|'
    r'where|why|how|which|whose|whom)\b', re.IGNORECASE,
)
NEGATION_CUES = {
    'not', 'never', 'cannot', 'neither', 'nor', 'without', 'deny', 'denies', 'denied',
    'denying', 'debunk', 'debunks', 'debunked', 'refute', 'refutes', 'refuted',
}
ATTRIBUTION_CUES = {
    'say', 'says', 'said', 'claim', 'claims', 'claimed', 'quote', 'quotes', 'quoted',
    'report', 'reports', 'reported', 'allege', 'alleges', 'alleged', 'according',
}


def rewrite_candidates(title):
    # Never rewrite quoted words, questions, or visible URLs/usernames.
    if '?' in title or QUOTE_DELIMITER.search(title) or re.search(r'https?://|www\.|[@#]', title, re.I):
        return
    hit = CONTRACTION.search(title)
    if hit:
        old_word = hit[0]
        new_word = NEGATIVE_FORMS[old_word.lower().replace('’', "'")]
        if old_word.isupper():
            new_word = new_word.upper()
        elif old_word[0].isupper():
            new_word = new_word.capitalize()
        yield title[:hit.start()] + new_word + title[hit.end():], 'negative_contraction'
    # One typographic substitution in an alphabetic compound, never in a range or a number.
    typographic, count = re.subn(r'(?<=[A-Za-z])[\u2010\u2011](?=[A-Za-z])', '-', title, count=1)
    if count:
        yield typographic, 'compound_hyphen'
    # Plain title fragments and declaratives often omit the final full stop.
    trimmed = title.rstrip()
    if trimmed and trimmed[-1].isalpha() and not QUESTION_START.match(trimmed):
        yield trimmed + '.', 'terminal_period'


def make_rewrite_pairs(df, tokenizer, excluded_titles=()):
    excluded = {str(title).strip().casefold() for title in excluded_titles}
    excluded.update(str(title).strip().casefold() for title in df['title'])
    pairs = {}
    claimed = set()
    for item in df.itertuples(index=False):
        title = str(item.title)
        original_ids = tokenizer.encode(title, add_special_tokens=True, truncation=False)
        if len(original_ids) > MAX_LENGTH:
            continue
        for rewrite, rule in rewrite_candidates(title):
            normalized = rewrite.strip().casefold()
            if normalized in excluded or normalized in claimed:
                continue
            rewrite_ids = tokenizer.encode(rewrite, add_special_tokens=True, truncation=False)
            if rewrite_ids != original_ids and len(rewrite_ids) <= MAX_LENGTH:
                pairs[title] = (rewrite, rule, int(item.label))
                claimed.add(normalized)
                break
    return pairs


def cue_mask_for_ids(input_ids, tokenizer):
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    special_ids = set(tokenizer.all_special_ids)
    cues = torch.zeros((len(input_ids), 3), dtype=torch.bool)
    words = []
    for position, token in enumerate(tokens):
        if input_ids[position] in special_ids:
            continue
        if token.startswith('##') and words and words[-1][1][-1] == position - 1:
            word, positions = words[-1]
            words[-1] = (word + token[2:], [*positions, position])
        else:
            words.append((token, [position]))
    for idx, (word, positions) in enumerate(words):
        if word in NEGATION_CUES:
            cues[positions, 0] = True
        if word in ATTRIBUTION_CUES:
            cues[positions, 1] = True
        if any(char.isdecimal() for char in word):
            cues[positions, 2] = True
        # BERT WordPiece splits the apostrophe and t in n't forms.
        if idx >= 2 and word == 't' and words[idx-1][0] in {"'", '’'}:
            stem = words[idx-2][0]
            if stem.replace('’', "'") + "'t" in NEGATIVE_FORMS:
                contraction_positions = words[idx-2][1] + words[idx-1][1] + positions
                cues[contraction_positions, 0] = True
    return cues


class HeadlineExperimentDataset(NewsDataset):
    def __init__(self, df, tokenizer, pairs=None, use_cues=False):
        super().__init__(df, tokenizer)
        self.use_cues = use_cues
        self.pairs = None if pairs is None else {
            title: tokenizer.encode_plus(rewrite, max_length=MAX_LENGTH, padding='max_length', truncation=True)
            for title, (rewrite, _, _) in pairs.items()
        }

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if self.use_cues:
            item['cues'] = cue_mask_for_ids(item['input_ids'].tolist(), self.tokenizer)
        if self.pairs is not None:
            rewrite = self.pairs.get(str(self.texts[idx]))
            item['has_rewrite'] = rewrite is not None
            item['rewrite_ids'] = item['input_ids'] if rewrite is None else torch.tensor(rewrite['input_ids'])
            item['rewrite_mask'] = item['attention_mask'] if rewrite is None else torch.tensor(rewrite['attention_mask'])
        return item

# ========================
# 6. 训练与评估
# ========================
TEST_SEEDS = [4, 42, 999, 1314, 2024]
EPOCHS = 10
BATCH_SIZE = 32
MAX_REWRITES_PER_BATCH = 8
REWRITE_CE_WEIGHT = 0.25
KL_WEIGHT = 0.10
CUE_LEARNING_RATE = 1e-3

VARIANTS = {
    'baseline': (False, 0.0, False),
}
REPORT_METRICS = ('accuracy', 'macro_f1', 'weighted_f1', 'auc_real_positive', 'fake_recall')


def evaluate(model, loader, device, print_report=False):
    model.eval()
    preds, targets, probs_real = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            cues = batch.get('cues')
            with torch.cuda.amp.autocast():
                out, _ = model(ids, mask, None if cues is None else cues.to(device))
            probs_real.extend(torch.softmax(out.float(), dim=1)[:, 1].cpu().tolist())
            preds.extend(out.argmax(dim=1).cpu().tolist())
            targets.extend(batch['label'].tolist())

    labels, predictions = np.asarray(targets), np.asarray(preds)
    if print_report:
        print(classification_report(targets, preds, labels=[0, 1], target_names=['Fake', 'Real'],
                                    digits=6, zero_division=0))
    metrics = {
        'accuracy': float(np.mean(labels == predictions)),
        'macro_f1': float(f1_score(labels, predictions, labels=[0, 1], average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(labels, predictions, labels=[0, 1], average='weighted', zero_division=0)),
        'auc_real_positive': float(roc_auc_score(labels, probs_real)),
        'fake_recall': float(np.mean(predictions[labels == 0] == 0)),
    }
    return metrics


def backward_pass(model, batch, device, criterion_ce, criterion_scl, scaler, kl_weight):
    ids = batch['input_ids'].to(device)
    mask = batch['attention_mask'].to(device)
    labels = batch['label'].to(device)
    cues = batch.get('cues')
    indices = (torch.where(batch['has_rewrite'])[0][:MAX_REWRITES_PER_BATCH]
               if 'has_rewrite' in batch else None)
    n_pairs = 0 if indices is None else indices.numel()
    with torch.cuda.amp.autocast():
        logits, features = model(ids, mask, None if cues is None else cues.to(device))
        clean_loss = criterion_ce(logits, labels) + 0.1 * criterion_scl(features, labels)
    teacher = torch.softmax(logits.detach().float().index_select(0, indices.to(device)), dim=1) if n_pairs else None
    scaler.scale(clean_loss).backward()
    total_loss = clean_loss.detach()
    if not n_pairs:
        return total_loss, None, 0

    # Backpropagate the original batch before adding the rewritten view to limit peak memory.
    paired_ids = batch['rewrite_ids'].index_select(0, indices).to(device)
    paired_mask = batch['rewrite_mask'].index_select(0, indices).to(device)
    paired_y = labels.index_select(0, indices.to(device))
    with torch.cuda.amp.autocast():
        rewrite_logits, _ = model(paired_ids, paired_mask)
        rewrite_ce = criterion_ce(rewrite_logits, paired_y)
    # The first distribution is a detached, sample-matched teacher. Both arms log KL.
    kl = F.kl_div(F.log_softmax(rewrite_logits.float(), dim=1), teacher, reduction='batchmean')
    pair_loss = REWRITE_CE_WEIGHT * rewrite_ce + kl_weight * kl
    scaler.scale(pair_loss).backward()
    return total_loss + pair_loss.detach(), kl.detach(), n_pairs


def train_model(model, train_loader, val_loader, class_weights, kl_weight, checkpoint_path):
    device = next(model.parameters()).device
    scaler = torch.cuda.amp.GradScaler()
    criterion_ce = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
    criterion_scl = SupConLoss(temperature=0.1).to(device)
    cue_bias = model.enhancer.cue_bias
    if cue_bias is None:
        parameters = model.parameters()
    else:
        parameters = [
            {'params': [parameter for parameter in model.parameters() if parameter is not cue_bias]},
            {'params': [cue_bias], 'lr': CUE_LEARNING_RATE, 'weight_decay': 0.0},
        ]
    optimizer = optim.AdamW(parameters, lr=2e-5, weight_decay=0.01)
    awp = AWP(model, optimizer, adv_lr=1e-3, adv_eps=1e-3)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps, num_cycles=0.5
    )

    best_f1, best_epoch, best_weights = -float('inf'), None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, total_kl, seen_pairs, steps_with_pairs = 0.0, 0.0, 0, 0
        for batch in tqdm(train_loader, desc=f'Epoch {epoch}/{EPOCHS}', leave=False):
            optimizer.zero_grad()
            loss, kl, n_pairs = backward_pass(model, batch, device, criterion_ce, criterion_scl, scaler, kl_weight)
            if epoch >= 3:
                try:
                    awp.attack_step()
                    backward_pass(model, batch, device, criterion_ce, criterion_scl, scaler, kl_weight)
                finally:
                    awp.restore()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            if n_pairs:
                total_kl += kl.item() * n_pairs
                seen_pairs += n_pairs
                steps_with_pairs += 1

        validation = evaluate(model, val_loader, device)
        if validation['weighted_f1'] > best_f1:
            best_f1 = validation['weighted_f1']
            best_epoch = epoch
            best_weights = None
            best_weights = {name: value.detach().to('cpu', copy=True) for name, value in model.state_dict().items()}
        avg_kl = f'{total_kl/seen_pairs:.6f}' if seen_pairs else 'n/a'
        print(f'Epoch {epoch:02d}/{EPOCHS} | train_loss={total_loss/len(train_loader):.6f} '
              f"| val_acc={validation['accuracy']:.6f} | val_macro_f1={validation['macro_f1']:.6f} "
              f"| val_weighted_f1={validation['weighted_f1']:.6f} | val_auc={validation['auc_real_positive']:.6f} "
              f'| pairs={seen_pairs} in {steps_with_pairs} steps | observed_kl={avg_kl} | best_epoch={best_epoch}', flush=True)

    model.load_state_dict(best_weights)
    save_main_checkpoint(best_weights, checkpoint_path)
    return best_epoch, best_f1


def test_same_title_pairs(model, test, tokenizer, pairs, use_cues, device):
    if not pairs:
        return {'rewrite_n': 0, 'rewrite_flip_rate': np.nan, 'rewrite_mean_abs_p_shift': np.nan}
    paired_test = test[test['title'].astype(str).isin(pairs)]
    rewritten_test = paired_test.copy()
    rewritten_test['title'] = rewritten_test['title'].map(lambda title: pairs[str(title)][0])
    loaders = [DataLoader(HeadlineExperimentDataset(frame, tokenizer, use_cues=use_cues), batch_size=BATCH_SIZE)
               for frame in (paired_test, rewritten_test)]
    flips, shift, count = 0, 0.0, 0
    labels, original_preds, rewrite_preds = [], [], []
    model.eval()
    with torch.no_grad():
        for original, rewritten in zip(*loaders):
            outputs = []
            for batch in (original, rewritten):
                cues = batch.get('cues')
                with torch.cuda.amp.autocast():
                    logits, _ = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                                      None if cues is None else cues.to(device))
                outputs.append(logits.float())
            first, second = outputs
            first_class, second_class = first.argmax(dim=1), second.argmax(dim=1)
            flips += (first_class != second_class).sum().item()
            shift += (first.softmax(dim=1)[:, 0] - second.softmax(dim=1)[:, 0]).abs().sum().item()
            count += first.size(0)
            labels.extend(original['label'].tolist())
            original_preds.extend(first_class.cpu().tolist())
            rewrite_preds.extend(second_class.cpu().tolist())
    return {
        'rewrite_n': count, 'rewrite_flip_rate': flips / count, 'rewrite_mean_abs_p_shift': shift / count,
        'pair_original_macro_f1': f1_score(labels, original_preds, labels=[0, 1], average='macro', zero_division=0),
        'pair_rewrite_macro_f1': f1_score(labels, rewrite_preds, labels=[0, 1], average='macro', zero_division=0),
    }


def pair_counts(pairs):
    counts = {}
    for _, rule, label in pairs.values():
        key = ('Fake' if label == 0 else 'Real') + '/' + rule
        counts[key] = counts.get(key, 0) + 1
    return counts


def split_id(frame):
    fingerprint = pd.util.hash_pandas_object(frame[['title', 'label']], index=True).to_numpy()
    return f'{int(np.bitwise_xor.reduce(fingerprint)):016x}'


def run_experiment():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    if trng_source.buffer is not None and trng_source.file_size < BATCH_SIZE * MAX_LENGTH * 768:
        raise ValueError('The attached offline entropy file is shorter than one maximum-size mask.')
    mask_mode = 'file-backed' if trng_source.buffer is not None else 'torch.rand fallback (file unavailable)'
    tf_version = getattr(sys.modules.get('transformers'), '__version__', 'unknown')
    print(f'PyTorch={torch.__version__} | Transformers={tf_version} | device={device} | CUDA={torch.version.cuda}')
    if device == 'cuda':
        print(f'GPU={torch.cuda.get_device_name(0)}')
    print(f'Variants={list(VARIANTS)} | seeds={TEST_SEEDS} | epochs={EPOCHS} | batch={BATCH_SIZE} | length={MAX_LENGTH}')
    print('Base training: AdamW lr=2e-5 wd=0.01, cosine 10% warmup, CE smoothing=0.1, '
          'SCL weight=0.1 temperature=0.1, AWP from epoch 3, four legacy Fake augmentation passes.')
    print(f'Mask source={mask_mode} | size={trng_source.file_size} bytes | offsets reset per variant')
    print('Validation selection=Weighted-F1 | AUC positive=Real', flush=True)

    # Prepare each split and the candidate rewrites used to build the held-out stress test.
    cohorts = {}
    for seed in TEST_SEEDS:
        set_seed(seed)
        train, val, test, class_weights, original_train = load_and_process_data(random_seed=seed)
        pairs = make_rewrite_pairs(original_train, tokenizer, [*train['title'], *val['title'], *test['title']])
        audit_pairs = make_rewrite_pairs(test, tokenizer, [*train['title'], *val['title'], *(pair[0] for pair in pairs.values())])
        cohorts[seed] = (train, val, test, class_weights, pairs, audit_pairs)
        print(f'Seed={seed} | train/val/test={len(train)}/{len(val)}/{len(test)} '
              f'| train_val_test_id={[split_id(frame) for frame in (train, val, test)]} '
              f'| candidate train rewrites={len(pairs)}/{len(original_train)} {pair_counts(pairs)} '
              f'| held-out stress pairs={len(audit_pairs)}/{len(test)} {pair_counts(audit_pairs)}', flush=True)

    rows = []
    for variant, (use_rewrites, kl_weight, use_cues) in VARIANTS.items():
        trng_source.ptr = 0
        for seed in TEST_SEEDS:
            set_seed(seed)
            train, val, test, class_weights, pairs, audit_pairs = cohorts[seed]
            train_data = HeadlineExperimentDataset(train, tokenizer, pairs if use_rewrites else None, use_cues)
            val_data = HeadlineExperimentDataset(val, tokenizer, use_cues=use_cues)
            test_data = HeadlineExperimentDataset(test, tokenizer, use_cues=use_cues)
            train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
            val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
            test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
            model = BERT_MAMBA_ADV(trng=trng_source, use_cue_bias=use_cues).to(device)
            params = sum(parameter.numel() for parameter in model.parameters())
            print(f'\n===== {variant} seed={seed} | params={params:,} | batches={len(train_loader)} '
                  f'| class_weights={class_weights.tolist()} | mask_start={trng_source.ptr} =====', flush=True)
            mask_start = trng_source.ptr
            filename = f"best_model_politifact_seed_{seed}.pth"
            best_epoch, best_val = train_model(
                model, train_loader, val_loader, class_weights, kl_weight, filename
            )
            print(f'Clean held-out test | n={len(test)} | best_epoch={best_epoch} | best_val_weighted_f1={best_val:.6f}')
            metrics = evaluate(model, test_loader, device, print_report=True)
            print(metrics)
            stability = test_same_title_pairs(model, test, tokenizer, audit_pairs, use_cues, device)
            print(f'Separate held-out rewrite stress test: {stability}')
            if use_cues:
                cue_counts = torch.stack([test_data[index]['cues'].any(dim=0) for index in range(len(test_data))]).sum(dim=0)
                print(f'Clean test titles with cues [negation, attribution, number]: {cue_counts.tolist()}')
                print('Best-checkpoint cue bias [prototype × negation, attribution, number]:',
                      model.enhancer.cue_bias.detach().tanh().cpu().tolist())
                cue_off_loader = DataLoader(NewsDataset(test, tokenizer), batch_size=BATCH_SIZE, shuffle=False)
                probe = evaluate(model, cue_off_loader, device)
                print(f"Same weights with cue bias disabled: macro_f1={probe['macro_f1']:.6f} "
                      f"auc={probe['auc_real_positive']:.6f}")
            print(f'Mask offset at end={trng_source.ptr}', flush=True)
            rows.append({'variant': variant, 'seed': seed, 'best_epoch': best_epoch,
                         'test_n': len(test), 'mask_start': mask_start, 'mask_end': trng_source.ptr,
                         'checkpoint': filename, **metrics, **stability})
            pd.DataFrame(rows).to_csv('seed_results.csv', index=False)
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()

    results = pd.DataFrame(rows)
    print('\n===== Per-seed results =====')
    print(results.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    measures = (*REPORT_METRICS, 'rewrite_flip_rate', 'rewrite_mean_abs_p_shift')
    summary = results[list(measures)]
    pd.DataFrame({'mean': summary.mean(), 'population_sd': summary.std(ddof=0)}).to_csv('summary.csv')
    print('\n===== Mean ± population SD (ddof=0) =====')
    for variant, group in results.groupby('variant', sort=False):
        print(variant, '|', ' | '.join(f'{col}={group[col].mean():.6f}±{group[col].std(ddof=0):.6f}' for col in measures))


if __name__ == '__main__':
    run_experiment()
"""

LEGACY_FILE_SOURCE = r"""import os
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
from tqdm import tqdm
from sklearn.metrics import f1_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings

# ========================
# 1. 基础组件 (物理真随机熵源与环境配置)
# ========================
try:
    from mamba_ssm import Mamba
    print(f"✓ Mamba-ssm imported successfully. (Torch: {torch.__version__})")
except ImportError:
    print("❌ Error: mamba-ssm not found.")
    sys.exit(1)

warnings.filterwarnings("ignore")

# 离线物理真随机数源 
class TRNGSource:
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
                print(f"⚛️ TRNG Source Loaded: {self.file_size / 1024 / 1024:.2f} MB")
            except:
                self.buffer = None
                print("⚠️ Warning: Failed to load TRNG Source.")
    
    def get_uniform(self, shape, device='cpu'):
        if self.buffer is None:
            # 容错机制：如果没有读取到文件，退化为标准伪随机
            return torch.rand(shape, device=device)
        num = np.prod(shape)
        if self.ptr + num > self.file_size:
            self.ptr = 0
        data = self.buffer[self.ptr : self.ptr + num]
        self.ptr += num
        # 将 uint8 [0, 255] 映射到 float [0.0, 1.0]
        return torch.from_numpy((data.astype(np.float32) + 0.5) / 256.0).view(shape).to(device)

# 初始化 TRNG 源 
ENTROPY_PATH = '/kaggle/input/quantum/offline_entropy.bin' 
trng_source = TRNGSource(ENTROPY_PATH)
if trng_source.buffer is None or trng_source.file_size < 32 * 128 * 768:
    raise RuntimeError(f"Cannot read enough bytes from the configured entropy file {ENTROPY_PATH}")

# 设置标准随机种子 (在统计显著性实验中，每次循环都会调用此函数重置环境)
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
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        # 6+6 模式: 替换 BERT 的后 6 层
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
# 5. 数据处理
# ========================
def load_and_process_data(random_seed):
    real_path = '/kaggle/input/politifact/politifact_real.csv'
    fake_path = '/kaggle/input/politifact/politifact_fake.csv'
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        train_df = pd.DataFrame({'title': ['Real']*50+['Fake']*50, 'label': [1]*50+[0]*50})
        return train_df, train_df.copy(), train_df.copy(), torch.tensor([1.0, 1.0])

    print(f"📂 Loading PolitiFact Data (Seed {random_seed})...")
    real_df = pd.read_csv(real_path)[['title']].dropna().copy(); real_df['label'] = 1
    fake_df = pd.read_csv(fake_path)[['title']].dropna().copy(); fake_df['label'] = 0
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df.drop_duplicates(subset=['title'], inplace=True)
    
    train_df, temp = train_test_split(df, test_size=0.2, random_state=random_seed, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=random_seed, stratify=temp['label'])
    
    aug = DataAugmenter()
    fake_train = train_df[train_df['label']==0].copy()
    augmented_fakes = []
    
    for _ in range(4): 
        temp_aug = fake_train.copy()
        temp_aug['title'] = temp_aug['title'].apply(lambda x: aug.random_perturbation(x))
        augmented_fakes.append(temp_aug)
        
    train_df = pd.concat([train_df] + augmented_fakes, ignore_index=True).drop_duplicates(subset=['title']).sample(frac=1, random_state=random_seed)
    
    n_fake = len(train_df[train_df['label']==0])
    n_real = len(train_df[train_df['label']==1])
    n_total = len(train_df)
    weight_fake = n_total / (2 * n_fake)
    weight_real = n_total / (2 * n_real)
    class_weights = torch.tensor([weight_fake, weight_real], dtype=torch.float32)
    
    return train_df, val_df, test_df, class_weights

class NewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df['title'].tolist()
        self.labels = df['label'].tolist()
        self.tokenizer = tokenizer
        
    def __len__(self): return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer.encode_plus(text, max_length=128, padding='max_length', truncation=True)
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
    
    f1 = f1_score(targets, preds, average='weighted')
    auc = 0.0
    try:
        auc = roc_auc_score(targets, raw_preds)
    except:
        pass
        
    if print_report:
        print("\n" + "="*40)
        print(f"🏆 Final Weighted F1: {f1:.4f}")
        print(classification_report(targets, preds, target_names=['Fake', 'Real'], digits=4))
        print(f"🌟 AUC-ROC Score: {auc:.4f}")
        print("="*40)
        
    return f1, auc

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
                    loss_ce_adv = criterion_ce(logits_adv, y)
                    loss_scl_adv = criterion_scl(features_adv, y)
                    loss_awp = loss_ce_adv + lambda_scl * loss_scl_adv
                scaler.scale(loss_awp).backward()
                awp.restore() 
            
            scaler.step(optimizer); scaler.update(); scheduler.step()
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")
            
        val_f1, _ = evaluate(model, val_loader, device)
        print(f"✅ Ep {epoch+1} | Avg Loss: {total_loss/len(train_loader):.4f} | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            
    return model

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # 替换为全新的种子 999
    TEST_SEEDS = [42, 2024, 1314, 999, 4]
    
    all_f1_scores = []
    all_auc_scores = []
    
    for seed in TEST_SEEDS:
        print("\n" + "#"*60)
        print(f"🔄 STARTING EXPERIMENT WITH SEED: {seed}")
        print("#"*60)
        
        # 1. 严格重置全局状态
        set_seed(seed)
        
        # 2. 根据新种子加载并切分数据
        train_df, val_df, test_df, class_weights = load_and_process_data(random_seed=seed)
        
        train_dl = DataLoader(NewsDataset(train_df, tokenizer), batch_size=32, shuffle=True, num_workers=2)
        val_dl = DataLoader(NewsDataset(val_df, tokenizer), batch_size=32, shuffle=False)
        test_dl = DataLoader(NewsDataset(test_df, tokenizer), batch_size=32, shuffle=False)
        
        # 3. 重新初始化模型权重
        print(f"🏗️ Initializing Model for Seed {seed}...")
        model = BERT_MAMBA_ADV(trng=trng_source).to(device)
        
        # 4. 训练当前种子下的模型
        model_save_path = os.path.join(SUPPLEMENT_CHECKPOINT_DIR, f'best_model_politifact_seed_{seed}.pth')
        train_model(model, train_dl, val_dl, class_weights, epochs=10, save_path=model_save_path)
        
        # 5. 最终验证
        print(f"\n🏁 Final Evaluation for Seed {seed}:")
        model.load_state_dict(torch.load(model_save_path))
        test_f1, test_auc = evaluate(model, test_dl, device, print_report=True)
        
        all_f1_scores.append(test_f1)
        all_auc_scores.append(test_auc)
        os.remove(model_save_path)
        
    # ========================
    # 7. 计算并打印统计显著性结果 (Mean ± Std)
    # ========================
    mean_f1 = np.mean(all_f1_scores)
    std_f1 = np.std(all_f1_scores)
    mean_auc = np.mean(all_auc_scores)
    std_auc = np.std(all_auc_scores)
    
    print("\n" + "★"*60)
    print("📊 STATISTICAL SIGNIFICANCE RESULTS (5 SEEDS)")
    print("★"*60)
    print(f"Seeds tested:      {TEST_SEEDS}")
    print(f"Weighted F1: {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"AUC-ROC:           {mean_auc:.4f} ± {std_auc:.4f}")
    print("★"*60)
"""

LEGACY_PRNG_SOURCE = r"""import os
# 禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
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
from sklearn.metrics import f1_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings
import copy
import gc

# ========================
# 1. 基础组件 (环境配置)
# ========================
try:
    from mamba_ssm import Mamba
    print(f"✓ Mamba-ssm imported successfully. (Torch: {torch.__version__})")
except ImportError:
    print("❌ Error: mamba-ssm not found.")
    sys.exit(1)

warnings.filterwarnings("ignore")

# 设置标准随机种子 (在统计显著性实验中，每次循环都会调用此函数重置环境)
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
    def __init__(self, d_model=768):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model//2), nn.GELU(), nn.Linear(d_model//2, d_model), nn.Dropout(0.1))
        self.bi_mamba = BiDirectionalMambaBlock(d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dropout_rate = 0.1
        
    def forward(self, hidden_states, *args, **kwargs):
        residual = hidden_states
        out = self.bi_mamba(self.adapter(hidden_states))
        
        if self.training:
            out = F.dropout(out, p=self.dropout_rate, training=True)
            
        return (self.ln(out + residual),)

class BERT_MAMBA_ADV(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        
        # 6+6 模式: 替换 BERT 的后 6 层
        for idx in range(6, 12): 
            self.bert.encoder.layer[idx] = BidirectionalMambaBertLayer(d_model=768)
        
        self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4)
        self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)

    def forward(self, input_ids=None, attention_mask=None):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        decoupled_feats = self.enhancer(last_hidden_state, attention_mask)
        logits = self.classifier(decoupled_feats)
        return logits, decoupled_feats

# ========================
# 5. 数据处理
# ========================
def load_and_process_data(random_seed):
    real_path = '/kaggle/input/politifact/politifact_real.csv'
    fake_path = '/kaggle/input/politifact/politifact_fake.csv'
    
    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        train_df = pd.DataFrame({'title': ['Real']*50+['Fake']*50, 'label': [1]*50+[0]*50})
        return train_df, train_df.copy(), train_df.copy(), torch.tensor([1.0, 1.0])

    print(f"📂 Loading PolitiFact Data (Seed {random_seed})...")
    real_df = pd.read_csv(real_path)[['title']].dropna().copy(); real_df['label'] = 1
    fake_df = pd.read_csv(fake_path)[['title']].dropna().copy(); fake_df['label'] = 0
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df.drop_duplicates(subset=['title'], inplace=True)
    
    train_df, temp = train_test_split(df, test_size=0.2, random_state=random_seed, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=random_seed, stratify=temp['label'])
    
    aug = DataAugmenter()
    fake_train = train_df[train_df['label']==0].copy()
    augmented_fakes = []
    
    for _ in range(4): 
        temp_aug = fake_train.copy()
        temp_aug['title'] = temp_aug['title'].apply(lambda x: aug.random_perturbation(x))
        augmented_fakes.append(temp_aug)
        
    train_df = pd.concat([train_df] + augmented_fakes, ignore_index=True).drop_duplicates(subset=['title']).sample(frac=1, random_state=random_seed)
    
    n_fake = len(train_df[train_df['label']==0])
    n_real = len(train_df[train_df['label']==1])
    n_total = len(train_df)
    weight_fake = n_total / (2 * n_fake)
    weight_real = n_total / (2 * n_real)
    class_weights = torch.tensor([weight_fake, weight_real], dtype=torch.float32)
    
    return train_df, val_df, test_df, class_weights

class NewsDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df['title'].tolist()
        self.labels = df['label'].tolist()
        self.tokenizer = tokenizer
        
    def __len__(self): return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer.encode_plus(text, max_length=128, padding='max_length', truncation=True)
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
    
    f1 = f1_score(targets, preds, average='weighted')
    auc = 0.0
    try:
        auc = roc_auc_score(targets, raw_preds)
    except:
        pass
        
    if print_report:
        print("\n" + "="*40)
        print(f"🏆 Final Weighted F1: {f1:.4f}")
        print(classification_report(targets, preds, target_names=['Fake', 'Real'], digits=4))
        print(f"🌟 AUC-ROC Score: {auc:.4f}")
        print("="*40)
        
    return f1, auc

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
                    loss_ce_adv = criterion_ce(logits_adv, y)
                    loss_scl_adv = criterion_scl(features_adv, y)
                    loss_awp = loss_ce_adv + lambda_scl * loss_scl_adv
                scaler.scale(loss_awp).backward()
                awp.restore() 
            
            scaler.step(optimizer); scaler.update(); scheduler.step()
            total_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")
            
        val_f1, _ = evaluate(model, val_loader, device)
        print(f"✅ Ep {epoch+1} | Avg Loss: {total_loss/len(train_loader):.4f} | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), save_path)
            
    return model

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # 替换为全新的种子 999
    TEST_SEEDS = [42, 2024, 1314, 999, 4]
    
    all_f1_scores = []
    all_auc_scores = []
    
    for seed in TEST_SEEDS:
        print("\n" + "#"*60)
        print(f"🔄 STARTING EXPERIMENT WITH SEED: {seed}")
        print("#"*60)
        
        # 1. 严格重置全局状态
        set_seed(seed)
        
        # 2. 根据新种子加载并切分数据
        train_df, val_df, test_df, class_weights = load_and_process_data(random_seed=seed)
        
        train_dl = DataLoader(NewsDataset(train_df, tokenizer), batch_size=32, shuffle=True, num_workers=2)
        val_dl = DataLoader(NewsDataset(val_df, tokenizer), batch_size=32, shuffle=False)
        test_dl = DataLoader(NewsDataset(test_df, tokenizer), batch_size=32, shuffle=False)
        
        # 3. 重新初始化模型权重
        print(f"🏗️ Initializing Model for Seed {seed}...")
        model = BERT_MAMBA_ADV().to(device)
        
        # 4. 训练当前种子下的模型
        model_save_path = os.path.join(SUPPLEMENT_CHECKPOINT_DIR, f'best_model_politifact_seed_{seed}.pth')
        train_model(model, train_dl, val_dl, class_weights, epochs=10, save_path=model_save_path)
        
        # 5. 最终验证
        print(f"\n🏁 Final Evaluation for Seed {seed}:")
        model.load_state_dict(torch.load(model_save_path))
        test_f1, test_auc = evaluate(model, test_dl, device, print_report=True)
        
        all_f1_scores.append(test_f1)
        all_auc_scores.append(test_auc)
        os.remove(model_save_path)
        
    # ========================
    # 7. 计算并打印统计显著性结果 (Mean ± Std)
    # ========================
    mean_f1 = np.mean(all_f1_scores)
    std_f1 = np.std(all_f1_scores)
    mean_auc = np.mean(all_auc_scores)
    std_auc = np.std(all_auc_scores)
    
    print("\n" + "★"*60)
    print("📊 STATISTICAL SIGNIFICANCE RESULTS (5 SEEDS)")
    print("★"*60)
    print(f"Seeds tested:      {TEST_SEEDS}")
    print(f"Weighted F1: {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"AUC-ROC:           {mean_auc:.4f} ± {std_auc:.4f}")
    print("★"*60)
"""

BRIDGE_SOURCE = r"""# ============================================================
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

import os
from IPython.display import display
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


# -----------------------------
# 1. Config
# -----------------------------
SEEDS = [42, 4, 1314, 999, 2024]
EPOCHS = 10
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = "exp3_bridge_control_revised"
os.makedirs(OUTPUT_DIR, exist_ok=True)

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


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
        self.bert = BertModel.from_pretrained("bert-base-uncased")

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
    control_path = os.path.join(
        SUPPLEMENT_CHECKPOINT_DIR, f"best_model_politifact_seed_{seed}_non_bottleneck.pth"
    )

    model = BERT_MAMBA_NONBOTTLENECK_ADV().to(DEVICE)

    if os.path.exists(control_path):
        print(f"Loading existing Non-bottleneck checkpoint: {control_path}")
        model.load_state_dict(torch.load(control_path, map_location=DEVICE))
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
        model.load_state_dict(torch.load(control_path, map_location=DEVICE))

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
    ib_path = os.path.join(
        BERMAMBA_REFERENCE_DIR, f"best_model_politifact_seed_{seed}.pth"
    )
    if not os.path.exists(ib_path):
        raise FileNotFoundError(f"Cannot find original IB checkpoint: {ib_path}")

    print(f"\nLoading Full IB BerMamba: {ib_path}")
    ib_model = BERT_MAMBA_ADV().to(DEVICE)
    ib_model.load_state_dict(torch.load(ib_path, map_location=DEVICE))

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
    print(f"Bridge test | seed={seed} | bottleneck={ib_row} | non_bottleneck={nb_row}", flush=True)
    os.remove(nb_path)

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
display(result_df)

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
    display(mean_std_df)

    print("\nSaved:")
    print(mean_std_path)
"""

MAMBA2_SOURCE = r"""# ============================================================
# Experiment 7: Mamba-1 vs Mamba-2 Replacement Baseline
# ============================================================

import os
from IPython.display import display
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertModel
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score
from mamba_ssm import Mamba2


SEEDS = [42, 4, 1314, 999, 2024]
EPOCHS = 10
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = "exp7_mamba2_baseline"
os.makedirs(OUTPUT_DIR, exist_ok=True)


MAMBA2_D_STATE = 64

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


class BiDirectionalMamba2Block(nn.Module):
    def __init__(self, d_model=768, d_state=64, d_conv=4, expand=2):
        super().__init__()

        self.fwd = Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.bwd = Mamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.gate = nn.Linear(d_model * 2, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        f_out = self.fwd(x)
        b_out = torch.flip(self.bwd(torch.flip(x, dims=[1])), dims=[1])
        cat_out = torch.cat([f_out, b_out], dim=-1)

        return F.silu(self.gate(cat_out)) * self.fusion(cat_out)


class BidirectionalMamba2BertLayer(nn.Module):
    def __init__(self, d_model=768, d_state=64):
        super().__init__()

        self.adapter = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.Dropout(0.1)
        )

        self.bi_mamba = BiDirectionalMamba2Block(
            d_model=d_model,
            d_state=d_state,
            d_conv=4,
            expand=2
        )

        self.ln = nn.LayerNorm(d_model)
        self.dropout_rate = 0.1

    def forward(self, hidden_states, *args, **kwargs):
        residual = hidden_states
        out = self.bi_mamba(self.adapter(hidden_states))

        if self.training:
            out = F.dropout(out, p=self.dropout_rate, training=True)

        return (self.ln(out + residual),)


class BERT_MAMBA2_ADV(nn.Module):
    def __init__(self, d_state=64):
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-uncased")

        for idx in range(6, 12):
            self.bert.encoder.layer[idx] = BidirectionalMamba2BertLayer(
                d_model=768,
                d_state=d_state
            )

        self.enhancer = MultiPrototypeDecoupler(
            hidden_dim=768,
            num_prototypes=4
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


def count_params_m(model):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total, trainable


def evaluate_metrics(model, loader):
    model.eval()

    labels_all = []
    preds_all = []
    probs_all = []

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, _ = model(ids, mask)

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            labels_all.extend(labels.cpu().numpy())
            preds_all.extend(preds.cpu().numpy())
            probs_all.extend(probs.cpu().numpy())

    y_true = np.array(labels_all)
    y_pred = np.array(preds_all)
    y_prob = np.array(probs_all)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": roc_auc_score(y_true, y_prob)
    }


def measure_latency_n1(model, dataset, warmup=30, repeat=100):
    model.eval()

    sample = dataset[0]
    ids = sample["input_ids"].unsqueeze(0).to(DEVICE)
    mask = sample["attention_mask"].unsqueeze(0).to(DEVICE)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(warmup):
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                _ = model(ids, mask)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(repeat):
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                _ = model(ids, mask)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end = time.perf_counter()

    return (end - start) * 1000.0 / repeat



results = []

for seed in SEEDS:
    MAMBA1_CKPT = os.path.join(
        BERMAMBA_REFERENCE_DIR, f"best_model_politifact_seed_{seed}.pth"
    )
    MAMBA2_CKPT = os.path.join(
        SUPPLEMENT_CHECKPOINT_DIR, f"best_model_politifact_seed_{seed}_mamba2_dstate64.pth"
    )
    train_df, val_df, test_df, class_weights = load_and_process_data(random_seed=seed)
    
    train_dataset = NewsDataset(train_df, tokenizer)
    val_dataset = NewsDataset(val_df, tokenizer)
    test_dataset = NewsDataset(test_df, tokenizer)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    
    set_seed(seed)
    
    mamba2_model = BERT_MAMBA2_ADV(
        d_state=MAMBA2_D_STATE
    ).to(DEVICE)
    
    if not os.path.exists(MAMBA2_CKPT):
        train_model(
            mamba2_model,
            train_loader,
            val_loader,
            class_weights,
            epochs=EPOCHS,
            save_path=MAMBA2_CKPT
        )
    
    mamba2_model.load_state_dict(
        torch.load(MAMBA2_CKPT, map_location=DEVICE)
    )
    
    
    if not os.path.exists(MAMBA1_CKPT):
        raise FileNotFoundError(f"Cannot find checkpoint: {MAMBA1_CKPT}")
    
    mamba1_model = BERT_MAMBA_ADV().to(DEVICE)
    mamba1_model.load_state_dict(
        torch.load(MAMBA1_CKPT, map_location=DEVICE)
    )
    
    
    
    m1_total, m1_trainable = count_params_m(mamba1_model)
    m1_metrics = evaluate_metrics(mamba1_model, test_loader)
    m1_latency = measure_latency_n1(mamba1_model, test_dataset)
    
    results.append({
        "seed": seed,
        "model": "BerMamba-Mamba1",
        "ssm_block": "Mamba",
        "d_state": 16,
        "params_m": m1_total,
        "trainable_params_m": m1_trainable,
        "latency_ms_N1": m1_latency,
        **m1_metrics
    })
    
    
    m2_total, m2_trainable = count_params_m(mamba2_model)
    m2_metrics = evaluate_metrics(mamba2_model, test_loader)
    m2_latency = measure_latency_n1(mamba2_model, test_dataset)
    
    results.append({
        "seed": seed,
        "model": "BerMamba-Mamba2",
        "ssm_block": "Mamba2",
        "d_state": MAMBA2_D_STATE,
        "params_m": m2_total,
        "trainable_params_m": m2_trainable,
        "latency_ms_N1": m2_latency,
        **m2_metrics
    })
    print(f"Mamba test | seed={seed} | Mamba-1={m1_metrics} | latency_ms={m1_latency:.4f}", flush=True)
    print(f"Mamba test | seed={seed} | Mamba-2={m2_metrics} | latency_ms={m2_latency:.4f}", flush=True)
    os.remove(MAMBA2_CKPT)
    del mamba1_model, mamba2_model

result_df = pd.DataFrame(results)
save_path = f"{OUTPUT_DIR}/mamba1_vs_mamba2_5seeds.csv"
result_df.to_csv(save_path, index=False)
print("\n=== Experiment 7: Mamba-1 vs Mamba-2 | Five Seeds ===")
display(result_df)
metric_cols = ["latency_ms_N1","accuracy","macro_f1","weighted_f1","macro_recall","macro_precision","auc"]
summary_df = result_df.groupby(["model","ssm_block","d_state"])[metric_cols].agg(["mean","std"]).reset_index()
summary_path = f"{OUTPUT_DIR}/mamba1_vs_mamba2_5seeds_mean_std.csv"
summary_df.to_csv(summary_path, index=False)
print("\n=== Mean ± Std Summary ===")
display(summary_df)
print(f"\nSaved: {save_path}")
print(f"Saved: {summary_path}")
"""

DEPTH_SOURCE = r"""# ============================================================
# Experiment 8 Revised:
# Pretraining-Budget Controlled BERT-Mamba Split Sensitivity
#
# Run only keep_bert_layers = 4 and 8
# Optional reference: existing BERT6+Mamba6 checkpoint, no retraining
# ============================================================

import os
from IPython.display import display
import time
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertModel
from transformers.models.bert.modeling_bert import BertLayer
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score


SEEDS = [42, 4, 1314, 999, 2024]
EPOCHS = 10
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RUN_KEEP_LAYERS_LIST = [4, 8]

INCLUDE_EXISTING_L6_MAMBA_REFERENCE = True
INCLUDE_FULL_BERT12_REFERENCE = False

OUTPUT_DIR = "exp8_pretraining_controlled_depth"
os.makedirs(OUTPUT_DIR, exist_ok=True)

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


class BERT_DEPTH_CONTROL_ADV(nn.Module):
    def __init__(self, keep_bert_layers=6, tail_type="mamba"):
        super().__init__()

        assert keep_bert_layers in list(range(0, 13))
        assert tail_type in ["mamba", "random_transformer", "full_pretrained"]

        self.keep_bert_layers = keep_bert_layers
        self.tail_type = tail_type

        self.bert = BertModel.from_pretrained("bert-base-uncased")

        if tail_type == "mamba":
            for idx in range(keep_bert_layers, 12):
                self.bert.encoder.layer[idx] = BidirectionalMambaBertLayer(
                    d_model=768
                )

        elif tail_type == "random_transformer":
            for idx in range(keep_bert_layers, 12):
                random_layer = BertLayer(self.bert.config)
                random_layer.apply(self.bert._init_weights)
                self.bert.encoder.layer[idx] = random_layer

        elif tail_type == "full_pretrained":
            assert keep_bert_layers == 12

        self.enhancer = MultiPrototypeDecoupler(
            hidden_dim=768,
            num_prototypes=4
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


def count_params_m(model):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return total, trainable


def evaluate_metrics(model, loader):
    model.eval()

    labels_all = []
    preds_all = []
    probs_all = []

    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, _ = model(ids, mask)

            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            labels_all.extend(labels.detach().cpu().numpy())
            preds_all.extend(preds.detach().cpu().numpy())
            probs_all.extend(probs.detach().cpu().numpy())

    y_true = np.array(labels_all)
    y_pred = np.array(preds_all)
    y_prob = np.array(probs_all)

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


def measure_latency_n1(model, dataset, warmup=10, repeat=30):
    model.eval()

    sample = dataset[0]
    ids = sample["input_ids"].unsqueeze(0).to(DEVICE)
    mask = sample["attention_mask"].unsqueeze(0).to(DEVICE)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(warmup):
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                _ = model(ids, mask)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(repeat):
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                _ = model(ids, mask)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end = time.perf_counter()

    return (end - start) * 1000.0 / repeat


def variant_name(keep_layers, tail_type):
    tail_layers = 12 - keep_layers

    if tail_type == "mamba":
        return f"BERT{keep_layers}-pretrained + Mamba{tail_layers}-random"

    if tail_type == "random_transformer":
        return f"BERT{keep_layers}-pretrained + Transformer{tail_layers}-random"

    if tail_type == "full_pretrained":
        return "BERT12-full-pretrained + PrototypeKAN"


def checkpoint_path(keep_layers, tail_type, seed):
    if tail_type == "mamba" and keep_layers == 6:
        return os.path.join(BERMAMBA_REFERENCE_DIR, f"best_model_politifact_seed_{seed}.pth")
    filename = f"best_model_seed_{seed}_keepBERT{keep_layers}_{tail_type}.pth"
    return os.path.join(SUPPLEMENT_CHECKPOINT_DIR, filename)


def run_variant(keep_layers, tail_type, seed, train_loader, val_loader, test_loader, test_dataset, class_weights, train_if_missing=True):
    cleanup_cuda()
    set_seed(seed)

    ckpt = checkpoint_path(keep_layers, tail_type, seed)

    print("\n" + "=" * 80, flush=True)
    print(f"Variant: {variant_name(keep_layers, tail_type)}", flush=True)
    print(f"Checkpoint: {ckpt}", flush=True)
    print("=" * 80, flush=True)

    model = BERT_DEPTH_CONTROL_ADV(
        keep_bert_layers=keep_layers,
        tail_type=tail_type
    ).to(DEVICE)

    total_params, trainable_params = count_params_m(model)

    trained_here = not os.path.exists(ckpt)
    if trained_here:
        if not train_if_missing:
            print(f"Checkpoint not found. Skip: {ckpt}", flush=True)
            del model
            cleanup_cuda()
            return None

        print("Training...", flush=True)

        train_model(
            model,
            train_loader,
            val_loader,
            class_weights,
            epochs=EPOCHS,
            save_path=ckpt
        )
    else:
        print("Found checkpoint. Loading directly.", flush=True)

    model.load_state_dict(
        torch.load(ckpt, map_location=DEVICE)
    )

    print("Evaluating...", flush=True)
    metrics = evaluate_metrics(model, test_loader)

    print("Measuring latency...", flush=True)
    latency = measure_latency_n1(model, test_dataset)

    row = {
        "seed": seed,
        "keep_bert_layers": keep_layers,
        "random_tail_layers": 12 - keep_layers,
        "tail_type": tail_type,
        "variant": variant_name(keep_layers, tail_type),
        "pretrained_bert_layers": keep_layers if tail_type != "full_pretrained" else 12,
        "params_m": total_params,
        "trainable_params_m": trainable_params,
        "latency_ms_N1": latency,
        **metrics
    }

    print(
        f"Done | keep={keep_layers} | tail={tail_type} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | "
        f"AUC={metrics['auc']:.4f} | "
        f"Latency={latency:.3f} ms",
        flush=True
    )

    del model
    cleanup_cuda()
    if trained_here and keep_layers in (4, 8):
        os.remove(ckpt)

    return row


results = []

for seed in SEEDS:
    print("\n" + "#" * 80, flush=True)
    print(f"Experiment 8 | Seed = {seed}", flush=True)
    print("#" * 80, flush=True)

    set_seed(seed)

    print("Loading data...", flush=True)

    train_df, val_df, test_df, class_weights = load_and_process_data(
        random_seed=seed
    )

    train_dataset = NewsDataset(train_df, tokenizer)
    val_dataset = NewsDataset(val_df, tokenizer)
    test_dataset = NewsDataset(test_df, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(
        f"Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}",
        flush=True
    )

    if INCLUDE_EXISTING_L6_MAMBA_REFERENCE:
        row = run_variant(
            keep_layers=6,
            tail_type="mamba",
            seed=seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_dataset=test_dataset,
            class_weights=class_weights,
            train_if_missing=False
        )
        if row is not None:
            row["reference_only"] = True
            results.append(row)

    for keep_layers in RUN_KEEP_LAYERS_LIST:
        row_mamba = run_variant(
            keep_layers=keep_layers,
            tail_type="mamba",
            seed=seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_dataset=test_dataset,
            class_weights=class_weights,
            train_if_missing=True
        )
        if row_mamba is not None:
            row_mamba["reference_only"] = False
            results.append(row_mamba)

        row_rand = run_variant(
            keep_layers=keep_layers,
            tail_type="random_transformer",
            seed=seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_dataset=test_dataset,
            class_weights=class_weights,
            train_if_missing=True
        )
        if row_rand is not None:
            row_rand["reference_only"] = False
            results.append(row_rand)

    if INCLUDE_FULL_BERT12_REFERENCE:
        row = run_variant(
            keep_layers=12,
            tail_type="full_pretrained",
            seed=seed,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_dataset=test_dataset,
            class_weights=class_weights,
            train_if_missing=False
        )
        if row is not None:
            row["reference_only"] = True
            results.append(row)


result_df = pd.DataFrame(results)

sort_order = {
    "mamba": 1,
    "random_transformer": 2,
    "full_pretrained": 3
}

result_df["tail_order"] = result_df["tail_type"].map(sort_order)
result_df = (
    result_df
    .sort_values(["seed", "keep_bert_layers", "tail_order"])
    .drop(columns=["tail_order"])
    .reset_index(drop=True)
)

save_path = f"{OUTPUT_DIR}/pretraining_controlled_depth_5seeds_run_4_8.csv"
result_df.to_csv(save_path, index=False)

print("\n=== Experiment 8: Pretraining-Budget Controlled Split Sensitivity | Five Seeds ===")
display(result_df)


controlled_df = result_df[
    (result_df["tail_type"].isin(["mamba", "random_transformer"])) &
    (result_df["keep_bert_layers"].isin(RUN_KEEP_LAYERS_LIST))
].copy()

pair_rows = []

for seed in SEEDS:
    for keep_layers in RUN_KEEP_LAYERS_LIST:
        mamba_row = controlled_df[
            (controlled_df["seed"] == seed) &
            (controlled_df["keep_bert_layers"] == keep_layers) &
            (controlled_df["tail_type"] == "mamba")
        ]

        rand_row = controlled_df[
            (controlled_df["seed"] == seed) &
            (controlled_df["keep_bert_layers"] == keep_layers) &
            (controlled_df["tail_type"] == "random_transformer")
        ]

        if len(mamba_row) == 1 and len(rand_row) == 1:
            mamba_row = mamba_row.iloc[0]
            rand_row = rand_row.iloc[0]

            pair_rows.append({
                "seed": seed,
                "keep_bert_layers": keep_layers,
                "pretrained_bert_layers": keep_layers,
                "random_tail_layers": 12 - keep_layers,

                "mamba_macro_f1": mamba_row["macro_f1"],
                "rand_transformer_macro_f1": rand_row["macro_f1"],
                "delta_macro_f1_mamba_minus_randT": mamba_row["macro_f1"] - rand_row["macro_f1"],

                "mamba_auc": mamba_row["auc"],
                "rand_transformer_auc": rand_row["auc"],
                "delta_auc_mamba_minus_randT": mamba_row["auc"] - rand_row["auc"],

                "mamba_latency_ms": mamba_row["latency_ms_N1"],
                "rand_transformer_latency_ms": rand_row["latency_ms_N1"],
                "delta_latency_mamba_minus_randT": mamba_row["latency_ms_N1"] - rand_row["latency_ms_N1"],

                "mamba_params_m": mamba_row["params_m"],
                "rand_transformer_params_m": rand_row["params_m"],
                "delta_params_mamba_minus_randT": mamba_row["params_m"] - rand_row["params_m"]
            })

pair_df = pd.DataFrame(pair_rows)

pair_save_path = f"{OUTPUT_DIR}/controlled_pairwise_delta_5seeds_run_4_8.csv"
pair_df.to_csv(pair_save_path, index=False)

print("\n=== Controlled Pairwise Delta: Mamba Tail minus Random Transformer Tail ===")
display(pair_df)


metric_cols = [
    "params_m",
    "trainable_params_m",
    "latency_ms_N1",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_recall",
    "macro_precision",
    "auc"
]

summary_df = (
    result_df
    .groupby(["keep_bert_layers", "tail_type", "variant"])[metric_cols]
    .agg(["mean", "std"])
    .reset_index()
)

summary_path = f"{OUTPUT_DIR}/pretraining_controlled_depth_5seeds_mean_std.csv"
summary_df.to_csv(summary_path, index=False)

print("\n=== Mean ± Std Summary ===")
display(summary_df)


if len(pair_df) > 0:
    pair_metric_cols = [
        "mamba_macro_f1",
        "rand_transformer_macro_f1",
        "delta_macro_f1_mamba_minus_randT",
        "mamba_auc",
        "rand_transformer_auc",
        "delta_auc_mamba_minus_randT",
        "mamba_latency_ms",
        "rand_transformer_latency_ms",
        "delta_latency_mamba_minus_randT",
        "mamba_params_m",
        "rand_transformer_params_m",
        "delta_params_mamba_minus_randT"
    ]

    pair_summary_df = (
        pair_df
        .groupby(["keep_bert_layers", "pretrained_bert_layers", "random_tail_layers"])[pair_metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )

    pair_summary_path = f"{OUTPUT_DIR}/controlled_pairwise_delta_5seeds_mean_std.csv"
    pair_summary_df.to_csv(pair_summary_path, index=False)

    print("\n=== Pairwise Delta Mean ± Std ===")
    display(pair_summary_df)
else:
    pair_summary_path = None


print("\nSaved:")
print(save_path)
print(pair_save_path)
print(summary_path)
if pair_summary_path is not None:
    print(pair_summary_path)
"""

TRANSFORMER6_SOURCE = r'''# -*- coding: utf-8 -*-
"""Kaggle T4：整份脚本粘贴到一个新 cell 后运行；无需其他实验cell的变量或类。

先运行你原notebook最上面的三个Mamba安装cell，启用GPU和Internet，挂载原PolitiFact两份CSV。
建议先运行00，再按01→02→03→04→05；最后运行99汇总。每个训练脚本都可独立执行。
01/02沿旧MobileBERT训练协议：L40、BS16、5轮、FP32、验证batch平均loss选模、seed42。
03/04/05是新的统一架构对照：L128、BS32、10轮、五seed、同增强/重加权/SCL/AWP/PRNG。
三个对照必须整体报告；其Full参考不等同于论文历史主cohort，不能直接导入0.9056等旧值。
划分使用主模型的Real先拼Fake→原始标题精确去重→80/10/10；所有脚本共享对应seed样本。
基线训练保留Real0/Fake1；控制组保留Fake0/Real1；划分先按统一canonical标签完成。
默认要求983条(Real557/Fake426)，即786/98/99；不符时停止，不会删样本硬凑99。
不会自动重装torch/Mamba，不会用随机骨干替代预训练加载失败。
v2：所有远程预训练权重均用safetensors，兼容原torch2.4环境；不关闭安全检查。
MobileBERT固定原仓库SFconvertbot转换commit；Pure-Mamba将官方安全权重严格载入原生结构。

可修改下方路径与CONFIG；五seed要一次预先固定，不能只挑最高结果。
输出位于单脚本指定的 Kaggle working 子目录。
断点恢复以完整epoch为单位，仅在该目录文件仍存在时有效。完成后删除冗余optimizer断点、
最佳验证权重保留在内存，测试后保存预测和指标。
"""

from pathlib import Path

VARIANT = 'bert6_transformer6'
EXPERIMENT = '04_bert6_transformer6_control'
REAL_CSV = "/kaggle/input/politifact/politifact_real.csv"
FAKE_CSV = "/kaggle/input/politifact/politifact_fake.csv"
OUTPUT_ROOT = str(Path.cwd())
EXPECTED_COUNTS = (983, 557, 426)
CONFIG = {'kind': 'matched',
 'protocol_version': 'matched_bert6_tail_prng_v1',
 'seeds': [42, 2024, 1314, 999, 4],
 'epochs': 10,
 'max_length': 128,
 'batch_size': 32,
 'learning_rate': 2e-05,
 'weight_decay': 0.01,
 'schedule': 'cosine',
 'amp': True,
 'clip_norm': None,
 'selection': 'validation_weighted_f1',
 'augmentation_passes': 4,
 'class_weighting': True,
 'label_smoothing': 0.1,
 'scl_weight': 0.1,
 'awp_start_epoch': 3,
 'save_resume': False,
 'resume': False,
 'rerun_completed': False,
 'keep_best_weights': False}

SHARED_TRAINING_CODE_SHA256 = 'ffd0ce60d9135103840fef16aa00a0e6b82c6854b066e68351eb16034dc0075a'
SCRIPT_BUILD_SHA256 = "038a36704bab66dedf08925581f4ce8e3f2032181a1037b3cf309f35706a1b7c"

"""Embedded shared implementation; distributed scripts do not import this file."""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import gc
import sys
import json
import math
import time
import random
import hashlib
import traceback
import platform
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from importlib import metadata as import_metadata

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, classification_report,
                             confusion_matrix)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup,
                          get_cosine_schedule_with_warmup)
from tqdm.auto import tqdm


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json_ready(data), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def atomic_csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    os.replace(temp, path)


def atomic_torch(path, data):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    torch.save(data, temp)
    os.replace(temp, path)


def digest(value):
    content = json.dumps(json_ready(value), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def resolve_csv(explicit, filename):
    explicit = Path(explicit)
    if explicit.is_file():
        return explicit
    matches = sorted(Path("/kaggle/input").rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Cannot uniquely locate {filename}. Set REAL_CSV/FAKE_CSV explicitly. "
            f"Matches: {[str(p) for p in matches]}")
    return matches[0]


def prepare_title_pool(real_path, fake_path, expected_counts=(983, 557, 426)):
    """Cell20/28 order: Real first, Fake second, dropna, exact-title keep-first.

    Do NOT normalize whitespace/case, remove prefixes, sort, augment, or adjust
    the number of test samples by deleting rows. Canonical split label: Fake0/Real1.
    """
    parts = []
    for path, label, source in [(real_path, 1, "Real"), (fake_path, 0, "Fake")]:
        frame = pd.read_csv(path)
        if "title" not in frame:
            raise ValueError(f"Missing 'title' column: {path}")
        part = frame[["title"]].dropna().copy()
        part["title"] = part["title"].astype(str)
        part["canonical_label"] = label
        part["source_class"] = source
        part["source_row"] = part.index
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    conflicts = raw.groupby("title", sort=False)["canonical_label"].nunique()
    conflict_titles = conflicts[conflicts > 1].index
    conflict_rows = raw[raw["title"].isin(conflict_titles)].copy()
    clean = raw.drop_duplicates("title", keep="first").reset_index(drop=True)
    clean["sample_id"] = clean["title"].map(
        lambda title: hashlib.sha256(title.encode("utf-8")).hexdigest())
    counts = (len(clean), int((clean.canonical_label == 1).sum()),
              int((clean.canonical_label == 0).sum()))
    if expected_counts is not None and tuple(counts) != tuple(expected_counts):
        raise ValueError(
            f"Expected (total, Real, Fake)={expected_counts}; found {counts}. "
            "Check that the original PolitiFact CSVs are attached. No rows will "
            "be invented or trimmed to force test n=99.")
    fingerprint = digest(clean[["sample_id", "canonical_label"]].to_dict("records"))
    info = {"counts_total_real_fake": counts, "raw_nonmissing_rows": len(raw),
            "removed_exact_duplicates": len(raw)-len(clean),
            "conflicting_title_count": len(conflict_titles),
            "duplicate_policy": "exact_title_keep_first_real_then_fake",
            "pool_sha256": fingerprint}
    return clean, conflict_rows, info


def split_title_pool(pool, seed):
    train, temp = train_test_split(pool, test_size=0.2, random_state=seed,
                                   stratify=pool["canonical_label"])
    val, test = train_test_split(temp, test_size=0.5, random_state=seed,
                                 stratify=temp["canonical_label"])
    splits = {"train": train.reset_index(drop=True),
              "validation": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    if len(pool) == 983 and tuple(len(splits[k]) for k in splits) != (786, 98, 99):
        raise AssertionError("Unexpected split sizes; refusing to crop the test set.")
    id_sets = [set(frame.sample_id) for frame in splits.values()]
    if any(id_sets[i] & id_sets[j] for i in range(3) for j in range(i)):
        raise AssertionError("Title overlap between raw train/validation/test.")
    split_hash = digest({k: v[["sample_id", "canonical_label"]].to_dict("records")
                         for k, v in splits.items()})
    return splits, split_hash


def augment_fake_training(train, seed, passes, forbidden_titles):
    """Preserve the legacy two-stage deletion/swap behavior, with local RNG.

    The same seed makes augmented titles identical across all three controls.
    Stop on cross-split collisions instead of silently changing the recipe.
    """
    rng = random.Random(seed)
    rows = train.to_dict("records")
    fake_rows = train[train.canonical_label == 0].to_dict("records")
    for pass_id in range(passes):
        for row in fake_rows:
            words = row["title"].split()
            if len(words) >= 4:
                if rng.random() < 0.5:
                    shorter = [w for w in words if rng.random() > 0.15]
                    if len(shorter) > 2:
                        words = shorter
                if len(words) >= 2 and rng.random() < 0.5:
                    a, b = rng.sample(range(len(words)), 2)
                    words[a], words[b] = words[b], words[a]
                title = " ".join(words)
            else:
                title = row["title"]
            rows.append({**row, "title": title, "augmentation_pass": pass_id+1})
    result = pd.DataFrame(rows).drop_duplicates("title", keep="first")
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    collision = sorted(set(result.title) & set(forbidden_titles))
    if collision:
        raise ValueError(
            f"Augmentation generated {len(collision)} validation/test duplicate "
            f"titles; stopped before training. Examples: {collision[:3]}. "
            "Choose and document a collision policy before rerunning all controls.")
    result["sample_id"] = result.title.map(
        lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    return result


def compute_metrics(y_true, y_pred, p_fake, fake_index):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p_fake = np.asarray(p_fake, dtype=float)
    if len(y_true) == 0 or not (len(y_true)==len(y_pred)==len(p_fake)):
        raise ValueError("Prediction lengths are inconsistent.")
    if not np.isfinite(p_fake).all() or ((p_fake < 0) | (p_fake > 1)).any():
        raise ValueError("Non-finite or invalid probabilities.")
    names = ["Fake", "Real"] if fake_index == 0 else ["Real", "Fake"]
    result = {
        "n": len(y_true), "accuracy": accuracy_score(y_true,y_pred),
        "macro_f1": f1_score(y_true,y_pred,labels=[0,1],average="macro",zero_division=0),
        "weighted_f1": f1_score(y_true,y_pred,labels=[0,1],average="weighted",zero_division=0),
        "auc_fake_positive": roc_auc_score((y_true==fake_index).astype(int),p_fake),
        "ap_fake_positive": average_precision_score((y_true==fake_index).astype(int),p_fake),
        "confusion_matrix_label_order": names,
        "confusion_matrix": confusion_matrix(y_true,y_pred,labels=[0,1]).tolist(),
        "class_report": classification_report(y_true,y_pred,labels=[0,1],
                         target_names=names,output_dict=True,zero_division=0),
    }
    if result["macro_f1"] > result["accuracy"] + 1e-12:
        raise AssertionError("Binary macro-F1 exceeds accuracy; inspect evaluation.")
    return json_ready(result)


class EncodedTitleDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length, fake_index):
        self.frame = frame.reset_index(drop=True).copy()
        self.encoded = tokenizer(self.frame.title.tolist(), add_special_tokens=True,
                                 truncation=True, padding="max_length",
                                 max_length=max_length, return_tensors="pt")
        if (self.encoded["attention_mask"].sum(dim=1)==0).any():
            raise ValueError("Tokenizer produced an empty title; no samples were dropped.")
        # Split membership always uses Fake0/Real1. Baselines retain legacy Real0/Fake1.
        canonical = self.frame.canonical_label.to_numpy(dtype=int)
        self.labels = torch.tensor(canonical if fake_index==0 else 1-canonical,
                                   dtype=torch.long)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        batch = {k:v[index] for k,v in self.encoded.items()
                 if k in ("input_ids","attention_mask","token_type_ids")}
        batch["labels"] = self.labels[index]
        return batch


MOBILEBERT_SAFE_REVISION = "a34c332593aea210dcccd7eaacdb3c9f62aa2700"


class HFSequenceClassifier(nn.Module):
    def __init__(self, checkpoint, revision=MOBILEBERT_SAFE_REVISION):
        super().__init__()
        # Main has a legacy .bin file. Pin SFconvertbot's equivalent safe
        # conversion in the original Google repository, compatible with torch2.4.
        self.model, self.loading_info = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, revision=revision, num_labels=2,
            use_safetensors=True, output_loading_info=True)
        missing = self.loading_info.get("missing_keys", [])
        missing_backbone = [key for key in missing
                            if key not in ("classifier.weight", "classifier.bias")]
        if (missing_backbone or self.loading_info.get("mismatched_keys")
                or self.loading_info.get("error_msgs")):
            raise RuntimeError(f"Incomplete pretrained MobileBERT load: {self.loading_info}")
    def forward(self,input_ids,attention_mask,token_type_ids=None):
        inputs={"input_ids":input_ids,"attention_mask":attention_mask}
        if token_type_ids is not None:
            inputs["token_type_ids"]=token_type_ids
        return self.model(**inputs).logits, None


class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()
    def isatty(self): return False


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False


def software_environment():
    versions={}
    for package in ["torch","transformers","mamba-ssm","causal-conv1d",
                    "numpy","pandas","scikit-learn","tokenizers"]:
        try: versions[package]=import_metadata.version(package)
        except import_metadata.PackageNotFoundError: versions[package]=None
    return {"python":platform.python_version(),"packages":versions,
            "torch_cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
            "gpu_total_bytes":torch.cuda.get_device_properties(0).total_memory,
            "seed_caveat":"Fixed RNG seeds do not guarantee deterministic custom CUDA kernels."}


def move_batch(batch,device):
    return {k:v.to(device,non_blocking=True) for k,v in batch.items()}


def forward_batch(model,batch):
    kwargs={k:v for k,v in batch.items() if k!="labels"}
    if VARIANT=="pure_mamba": kwargs.pop("token_type_ids",None)
    return model(**kwargs)


def evaluate_model(model,loader,criterion,device,amp,fake_index):
    model.eval(); losses=[]; truth=[]; pred=[]; probabilities=[]
    with torch.no_grad():
        for raw in loader:
            batch=move_batch(raw,device)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                logits,_=forward_batch(model,batch)
                loss=criterion(logits,batch["labels"])
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite evaluation loss.")
            probs=torch.softmax(logits.float(),dim=-1)
            losses.append(float(loss.item()))
            truth.extend(batch["labels"].cpu().tolist())
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
            probabilities.extend(probs.cpu().tolist())
    probabilities=np.asarray(probabilities)
    scores=compute_metrics(truth,pred,probabilities[:,fake_index],fake_index)
    scores["mean_batch_loss"]=float(np.mean(losses))
    return scores,np.asarray(truth),np.asarray(pred),probabilities


def cpu_model_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def capture_rng(generator):
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state_all(),
            "loader":generator.get_state()}


def restore_rng(rng,generator):
    random.setstate(rng["python"]);np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"]);torch.cuda.set_rng_state_all(rng["cuda"])
    generator.set_state(rng["loader"])


def make_model_and_tokenizer(device):
    if VARIANT=="mobilebert":
        checkpoint="google/mobilebert-uncased"
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,revision=MOBILEBERT_SAFE_REVISION)
        model=HFSequenceClassifier(checkpoint).to(device)
        meta={"checkpoint":checkpoint,"loader":"AutoModelForSequenceClassification",
              "weights_format":"safetensors","weights_revision":MOBILEBERT_SAFE_REVISION,
              "conversion_source":"https://huggingface.co/google/mobilebert-uncased/discussions/8",
              "loading_info":model.loading_info}
    elif VARIANT=="pure_mamba":
        tokenizer=build_pure_mamba_tokenizer()
        model=PureMambaClassifier(device=device)
        meta=pure_mamba_metadata(model,tokenizer)
    else:
        tokenizer=AutoTokenizer.from_pretrained("bert-base-uncased")
        model=ArchitectureClassifier(variant=VARIANT,mamba_pad_mode="legacy").to(device)
        meta=model.architecture_metadata()
    tokenizer.padding_side="right"
    meta.update({"total_parameters":sum(p.numel() for p in model.parameters()),
                 "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
                 "tokenizer":tokenizer.name_or_path,"tokenizer_class":type(tokenizer).__name__,
                 "hf_commit":getattr(getattr(model,"config",None),"_commit_hash",None)})
    return model,tokenizer,meta


def run_one_seed(pool,conflicts,pool_info,seed):
    device=torch.device("cuda:0")
    seed_everything(seed)
    splits,split_hash=split_title_pool(pool,seed)
    fake_index=0 if CONFIG["kind"]=="matched" else 1
    train=splits["train"].copy()
    if CONFIG["augmentation_passes"]:
        forbidden=set(splits["validation"].title)|set(splits["test"].title)
        train=augment_fake_training(train,seed,CONFIG["augmentation_passes"],forbidden)
    train_hash=digest(train[["sample_id","canonical_label"]].to_dict("records"))
    run_config={k:v for k,v in CONFIG.items() if k not in
                ("seeds","resume","rerun_completed","keep_best_weights","save_resume")}
    run_config.update({"seed":seed,"variant":VARIANT,"fake_label":fake_index,
                       "real_label":1-fake_index,"split_sha256":split_hash,
                       "train_after_augmentation_sha256":train_hash,
                       "pool_sha256":pool_info["pool_sha256"],
                       "script_build_sha256":SCRIPT_BUILD_SHA256,
                       "shared_training_code_sha256":SHARED_TRAINING_CODE_SHA256})
    run_id=digest(run_config)
    run_dir=Path(OUTPUT_ROOT)/EXPERIMENT/f"seed_{seed}"/run_id[:12]
    run_dir.mkdir(parents=True,exist_ok=True)
    metrics_path=run_dir/"test_metrics.json"
    pred_path=run_dir/"test_predictions.csv"
    done_path=run_dir/"COMPLETED.json"
    if done_path.exists() and not CONFIG["rerun_completed"]:
        done=json.loads(done_path.read_text(encoding="utf-8"))
        metrics=json.loads(metrics_path.read_text(encoding="utf-8"))
        predictions=pd.read_csv(pred_path)
        if (done["run_id"]!=run_id or metrics["run_id"]!=run_id or
                len(predictions)!=len(splits["test"]) or
                predictions.sample_id.tolist()!=splits["test"].sample_id.tolist() or
                done["predictions_sha256"]!=hashlib.sha256(pred_path.read_bytes()).hexdigest() or
                done.get("metrics_sha256")!=hashlib.sha256(metrics_path.read_bytes()).hexdigest()):
            raise RuntimeError(f"Completed-run artifacts are inconsistent: {run_dir}")
        print(f"Verified completed run; skipped training: {run_dir}")
        stale_resume=run_dir/"last_resume.pt"
        if stale_resume.exists(): stale_resume.unlink()
        return metrics
    if done_path.exists(): done_path.unlink()
    atomic_json(run_dir/"config.json",run_config)
    for name,frame in splits.items(): atomic_csv(run_dir/f"split_{name}.csv",frame)
    atomic_csv(run_dir/"train_after_augmentation.csv",train)
    atomic_csv(run_dir/"conflicting_source_titles.csv",conflicts)
    atomic_json(run_dir/"data_manifest.json",{**pool_info,"split_sha256":split_hash,
                "counts_before_augmentation":{k:len(v) for k,v in splits.items()},
                "train_after_augmentation":len(train),"train_sha256":train_hash})
    print(f"\nRun: {EXPERIMENT}, seed={seed}, output={run_dir}")
    print(f"Raw train/val/test: {[len(v) for v in splits.values()]}; train used={len(train)}")
    if len(conflicts):
        print("WARNING: conflicting source titles were handled by the logged legacy keep-first policy.")
    environment_path=run_dir/"environment.json"
    if environment_path.exists():
        atomic_json(run_dir/f"environment_invocation_{time.time_ns()}.json",software_environment())
    else:
        atomic_json(environment_path,software_environment())
    model,tokenizer,model_meta=make_model_and_tokenizer(device)
    atomic_json(run_dir/"model_metadata.json",model_meta)
    tokenizer.save_pretrained(run_dir/"tokenizer")
    train_set=EncodedTitleDataset(train,tokenizer,CONFIG["max_length"],fake_index)
    val_set=EncodedTitleDataset(splits["validation"],tokenizer,CONFIG["max_length"],fake_index)
    test_set=EncodedTitleDataset(splits["test"],tokenizer,CONFIG["max_length"],fake_index)
    generator=torch.Generator().manual_seed(seed)
    loader_kwargs={"batch_size":CONFIG["batch_size"],"num_workers":0,"pin_memory":True}
    train_loader=DataLoader(train_set,shuffle=True,generator=generator,**loader_kwargs)
    val_loader=DataLoader(val_set,shuffle=False,**loader_kwargs)
    test_loader=DataLoader(test_set,shuffle=False,**loader_kwargs)
    weights=None
    if CONFIG["class_weighting"]:
        counts=np.bincount(train_set.labels.numpy(),minlength=2)
        weights=torch.tensor(len(train)/(2*counts),dtype=torch.float32,device=device)
    criterion=nn.CrossEntropyLoss(weight=weights,label_smoothing=CONFIG["label_smoothing"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG["learning_rate"],
                  weight_decay=CONFIG["weight_decay"],eps=1e-8,betas=(0.9,0.999))
    steps=len(train_loader)*CONFIG["epochs"]
    schedule=get_linear_schedule_with_warmup if CONFIG["schedule"]=="linear" else get_cosine_schedule_with_warmup
    scheduler=schedule(optimizer,num_warmup_steps=int(0.1*steps),num_training_steps=steps)
    amp=CONFIG["amp"]
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    scl=SupConLoss(temperature=0.1) if CONFIG["scl_weight"] else None
    awp=AWP(model,optimizer,adv_lr=1e-3,adv_eps=1e-3) if CONFIG["awp_start_epoch"] else None
    best_value=float("inf") if CONFIG["selection"]=="mean_batch_validation_loss" else -float("inf")
    best_state=None;best_epoch=None;history=[];start_epoch=0
    last_path=run_dir/"last_resume.pt"
    if CONFIG["resume"] and last_path.exists() and not CONFIG["rerun_completed"]:
        state=torch.load(last_path,map_location="cpu",weights_only=False)
        if state["run_id"]!=run_id: raise RuntimeError("Resume config mismatch.")
        model.load_state_dict(state["model"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]);scaler.load_state_dict(state["scaler"])
        start_epoch=state["epoch"]+1;best_value=state["best_value"]
        best_state=state["best_state"];best_epoch=state["best_epoch"];history=state["history"]
        restore_rng(state["rng"],generator)
        del state
        print(f"Resumed after completed epoch {start_epoch}.")
    for epoch in range(start_epoch,CONFIG["epochs"]):
        model.train();torch.cuda.synchronize();epoch_start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        total_loss=0.;total_samples=0;skipped_steps=0
        for raw in tqdm(train_loader,desc=f"{EXPERIMENT} seed{seed} ep{epoch+1}",leave=False):
            batch=move_batch(raw,device);y=batch["labels"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                logits,features=forward_batch(model,batch)
                loss=criterion(logits,y)
                if scl is not None: loss=loss+CONFIG["scl_weight"]*scl(features,y)
            if not torch.isfinite(loss): raise FloatingPointError("Non-finite training loss; stopped.")
            scaler.scale(loss).backward()
            if awp is not None and epoch+1>=CONFIG["awp_start_epoch"]:
                try:
                    awp.attack_step()
                    with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=amp):
                        adv_logits,adv_features=forward_batch(model,batch)
                        adv_loss=criterion(adv_logits,y)
                        if scl is not None:
                            adv_loss=adv_loss+CONFIG["scl_weight"]*scl(adv_features,y)
                    if not torch.isfinite(adv_loss): raise FloatingPointError("Non-finite AWP loss.")
                    scaler.scale(adv_loss).backward()
                finally:
                    awp.restore()
            if CONFIG["clip_norm"] is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG["clip_norm"],error_if_nonfinite=True)
            old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()>=old_scale: scheduler.step()
            else: skipped_steps+=1
            total_loss+=loss.item()*len(y);total_samples+=len(y)
        torch.cuda.synchronize();training_seconds=time.perf_counter()-epoch_start
        val_metrics,_,_,_=evaluate_model(model,val_loader,criterion,device,amp,fake_index)
        value=val_metrics["mean_batch_loss"] if CONFIG["selection"]=="mean_batch_validation_loss" else val_metrics["weighted_f1"]
        improved=(value<best_value) if CONFIG["selection"]=="mean_batch_validation_loss" else (value>best_value)
        if improved:
            best_value=value;best_epoch=epoch+1;best_state=cpu_model_state(model)
        row={"epoch":epoch+1,"train_loss_sample_mean":total_loss/total_samples,
             "train_seconds":training_seconds,"val_loss_batch_mean":val_metrics["mean_batch_loss"],
             "val_accuracy":val_metrics["accuracy"],"val_macro_f1":val_metrics["macro_f1"],
             "val_weighted_f1":val_metrics["weighted_f1"],"val_auc_fake":val_metrics["auc_fake_positive"],
             "selected_checkpoint":bool(improved),"best_epoch":best_epoch,
             "amp_skipped_steps":skipped_steps,
             "peak_allocated_gib":torch.cuda.max_memory_allocated(device)/1024**3,
             "peak_reserved_gib":torch.cuda.max_memory_reserved(device)/1024**3}
        history.append(row)
        if CONFIG["save_resume"]:
            atomic_torch(last_path,{"run_id":run_id,"epoch":epoch,"model":model.state_dict(),
                         "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                         "scaler":scaler.state_dict(),"best_value":best_value,"best_epoch":best_epoch,
                         "best_state":best_state,"history":history,"rng":capture_rng(generator)})
        atomic_csv(run_dir/"training_log.csv",pd.DataFrame(history))
        print(f"epoch {epoch+1}: val loss={row['val_loss_batch_mean']:.6f}, "
              f"macro-F1={row['val_macro_f1']:.6f}, weighted-F1={row['val_weighted_f1']:.6f}, best={best_epoch}")
    if best_state is None: raise RuntimeError("No finite best validation checkpoint selected.")
    model.load_state_dict(best_state,strict=True)
    if CONFIG["keep_best_weights"]:
        atomic_torch(run_dir/"best_model.pt",{"model":best_state,"config":run_config,
                      "model_metadata":model_meta,"best_epoch":best_epoch})
    # The held-out test is evaluated once, only after all checkpoint selection.
    scores,truth,pred,probs=evaluate_model(model,test_loader,criterion,device,amp,fake_index)
    predictions=splits["test"][["sample_id","title","canonical_label"]].copy()
    predictions["true_label"]=truth;predictions["predicted_label"]=pred
    predictions["true_class"]=np.where(truth==fake_index,"Fake","Real")
    predictions["predicted_class"]=np.where(pred==fake_index,"Fake","Real")
    predictions["prob_fake"]=probs[:,fake_index];predictions["prob_real"]=probs[:,1-fake_index]
    predictions["seed"]=seed;predictions["run_id"]=run_id
    atomic_csv(pred_path,predictions)
    scores.update({"experiment":EXPERIMENT,"variant":VARIANT,"seed":seed,"run_id":run_id,
                   "best_epoch":best_epoch,"selection":CONFIG["selection"],
                   "split_sha256":split_hash,"pool_sha256":pool_info["pool_sha256"],
                   "train_after_augmentation_sha256":train_hash,
                   "protocol_kind":CONFIG["kind"],"fake_label":fake_index,
                   "parameters":model_meta["total_parameters"],"output_directory":str(run_dir)})
    atomic_json(metrics_path,scores)
    print("\nFINAL HELD-OUT TEST (unrounded values saved):")
    print(classification_report(truth,pred,labels=[0,1],
          target_names=(["Fake","Real"] if fake_index==0 else ["Real","Fake"]),digits=6,zero_division=0))
    print(f"Acc={scores['accuracy']:.6f}; macro-F1={scores['macro_f1']:.6f}; "
          f"weighted-F1={scores['weighted_f1']:.6f}; AUC(Fake+)={scores['auc_fake_positive']:.6f}")
    atomic_json(done_path,{"run_id":run_id,"predictions_sha256":hashlib.sha256(pred_path.read_bytes()).hexdigest(),
                          "metrics_sha256":hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
                          "test_n":len(predictions),"best_epoch":best_epoch})
    # Only this script's redundant resume file is removed after verified results.
    if last_path.exists(): last_path.unlink()
    return scores


def run_experiment():
    if CONFIG["selection"] not in ("mean_batch_validation_loss","validation_weighted_f1"):
        raise ValueError("Unknown checkpoint-selection rule.")
    if CONFIG["schedule"] not in ("linear","cosine"):
        raise ValueError("Unknown learning-rate schedule.")
    if CONFIG["epochs"] < 1 or len(CONFIG["seeds"]) != len(set(CONFIG["seeds"])):
        raise ValueError("Require positive epochs and unique seeds.")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable Kaggle GPU T4. This script does not silently switch to CPU.")
    real=resolve_csv(REAL_CSV,"politifact_real.csv")
    fake=resolve_csv(FAKE_CSV,"politifact_fake.csv")
    pool,conflicts,info=prepare_title_pool(real,fake,EXPECTED_COUNTS)
    parent=Path(OUTPUT_ROOT)/EXPERIMENT;parent.mkdir(parents=True,exist_ok=True)
    atomic_json(parent/"input_files.json",{"real":str(real),"fake":str(fake),"pool":info})
    results=[]
    with open(parent/"console.log","a",encoding="utf-8",buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
            print("\nEXPERIMENT",EXPERIMENT,"\nCONFIG",json.dumps(CONFIG,ensure_ascii=False))
            for seed in CONFIG["seeds"]:
                try:
                    results.append(run_one_seed(pool,conflicts,info,int(seed)))
                except Exception:
                    traceback.print_exc()
                    print("Stopped. Rerun after fixing the error; completed seeds are tracked by their results.")
                    raise
                finally:
                    gc.collect();torch.cuda.empty_cache()
                flat=[{k:r[k] for k in ["experiment","seed","accuracy","macro_f1","weighted_f1",
                        "auc_fake_positive","ap_fake_positive","n","best_epoch","run_id","output_directory"]}
                      for r in results]
                atomic_csv(parent/"seed_results.csv",pd.DataFrame(flat))
            summary={"experiment":EXPERIMENT,"n_seeds":len(results),"seeds":CONFIG["seeds"],
                     "kind":CONFIG["kind"],"sd_definition":"population SD, ddof=0",
                     "scope":"Baselines and matched-control recipes are distinct experimental cohorts."}
            for key in ["accuracy","macro_f1","weighted_f1","auc_fake_positive","ap_fake_positive"]:
                values=np.array([r[key] for r in results],dtype=float)
                summary[key]={"mean":float(values.mean()),"std_population":float(values.std(ddof=0)),
                              "std_sample":float(values.std(ddof=1)) if len(values)>1 else None}
            atomic_json(parent/"summary.json",summary)
            print("\nSUMMARY\n",json.dumps(summary,ensure_ascii=False,indent=2))
            print(f"Download {OUTPUT_ROOT} before ending the Kaggle session.")



"""Standalone model/loss helpers for the matched title-only architecture controls.

This file defines components only: importing it does not download weights, train,
read datasets, or execute an experiment. A model constructor loads the requested
pretrained BERT checkpoint when the caller explicitly invokes it.

Variants share pretrained BERT embeddings/layers 1--6 and the C=4, G=5 head:
  bert6_only          : prefix -> common head
  bert6_transformer6  : prefix -> six adapter/random-BertLayer wrappers -> head
  bermamba            : prefix -> six legacy adapter/bidirectional-Mamba wrappers

The Mamba path follows notebook cell 20 with ordinary PRNG dropout. In particular,
the default `mamba_pad_mode="legacy"` reverses the entire padded sequence in the
backward branch; it does NOT silently remove right-padding effects on the SSM.
Mask-aware prototype attention/max/mean pooling is preserved. `valid_prefix` is an
explicit opt-in alternative, not the default or an equivalent legacy checkpoint
evaluation. New controls should log the mode and use one fixed choice.

The Transformer control retains the common adapter, outer residual, dropout and
LayerNorm. Its randomly initialized BertLayer also has its native internal
residuals/normalizations/dropouts; this is a declared tail-system comparison.

For execution/parameter-accounting continuity, the legacy BERT pooler is retained
by default and its output is computed and discarded, as in the original
BertModel-based last_hidden_state classifier. It receives no loss gradient.
The discarded pretrained upper six BERT layers are never registered in the new
classifier. Existing legacy checkpoint keys are therefore not interchangeable
with this explicit-prefix implementation's state_dict.
"""

import copy
import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel
from transformers.models.bert.modeling_bert import BertLayer


ARCHITECTURE_VARIANTS = ("bert6_only", "bert6_transformer6", "bermamba")


def _bert_layer_output(layer: nn.Module, hidden: torch.Tensor,
                       additive_mask: torch.Tensor) -> torch.Tensor:
    """Accept the standard tuple or tensor return used by BERT layer versions."""
    output = layer(hidden, attention_mask=additive_mask)
    return output[0] if isinstance(output, (tuple, list)) else output


def _additive_bert_mask(attention_mask: torch.Tensor,
                        dtype: torch.dtype) -> torch.Tensor:
    # Bidirectional encoder key mask, matching BERT's ordinary eager path.
    mask = attention_mask[:, None, None, :].to(dtype=dtype)
    return (1.0 - mask) * torch.finfo(dtype).min


class BottleneckRepresentationAdapter(nn.Sequential):
    """Legacy LayerNorm -> 768/384/768 GELU adapter, with PRNG dropout."""

    def __init__(self, hidden_dim: int = 768, dropout: float = 0.1):
        super().__init__(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.Dropout(dropout),
        )


class RBFKANLayer(nn.Module):
    """Cell-20 RBF head: fixed [-2,2] centers and exp(-(x-center)^2).

    No learnable widths, rescaling, new activation, or additional bias is added.
    The fixed grid remains a non-trainable Parameter for legacy parameter counts.
    """

    def __init__(self, in_features: int = 768, out_features: int = 2,
                 grid_size: int = 5):
        super().__init__()
        if grid_size < 1:
            raise ValueError("grid_size must be positive")
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.grid = nn.Parameter(torch.linspace(-2, 2, grid_size),
                                 requires_grad=False)
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        rbf = torch.exp(-((x.unsqueeze(-1) - self.grid) ** 2))
        return base_out + torch.einsum("big,oig->bo", rbf, self.spline_weight)


class MultiPrototypeDecoupler(nn.Module):
    """Legacy C-query attention, query mean, masked max/mean, and projection."""

    def __init__(self, hidden_dim: int = 768, num_prototypes: int = 4,
                 num_heads: int = 8):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, text_features: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        if text_features.ndim != 3 or text_features.shape[1] == 0:
            raise ValueError("text_features must have shape [batch, length>0, hidden]")
        if attention_mask.shape != text_features.shape[:2]:
            raise ValueError("attention_mask must match batch and sequence dimensions")
        valid_mask = attention_mask.to(dtype=torch.bool)
        has_tokens = valid_mask.any(dim=1)
        # Valid BERT titles include CLS/SEP. This guard only prevents NaNs for an
        # accidentally all-padding row; it changes no normal title computation.
        safe_valid_mask = valid_mask.clone()
        safe_valid_mask[:, 0] = safe_valid_mask[:, 0] | (~has_tokens)

        protos = self.prototypes.unsqueeze(0).expand(text_features.size(0), -1, -1)
        attn_output, _ = self.cross_attention(
            query=protos, key=text_features, value=text_features,
            key_padding_mask=~safe_valid_mask,
        )
        proto_context = attn_output.mean(dim=1)
        proto_context = torch.where(has_tokens[:, None], proto_context,
                                    torch.zeros_like(proto_context))

        # Keep the source's float mask and resulting mixed-precision promotion.
        mask_expanded = valid_mask.unsqueeze(-1).float()
        text_masked = text_features * mask_expanded
        for_max = text_masked.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
        max_pool = for_max.max(dim=1).values
        max_pool = torch.where(has_tokens[:, None], max_pool,
                               torch.zeros_like(max_pool))
        avg_pool = text_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        combined = torch.cat([proto_context, max_pool, avg_pool], dim=1)
        return self.projection(combined)


def _reverse_valid_prefix(x: torch.Tensor,
                          attention_mask: torch.Tensor) -> torch.Tensor:
    """Reverse only the valid prefix of a right-padded batch (explicit opt-in)."""
    valid_mask = attention_mask.to(dtype=torch.bool)
    lengths = valid_mask.long().sum(dim=1)
    positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
    expected = positions < lengths[:, None]
    if not torch.equal(valid_mask, expected):
        raise ValueError("valid_prefix Mamba mode requires contiguous right padding")
    reverse_indices = torch.where(expected, lengths[:, None] - 1 - positions,
                                  positions)
    reverse_indices = reverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1))
    return x.gather(dim=1, index=reverse_indices)


class BiDirectionalMambaBlock(nn.Module):
    def __init__(self, d_model: int = 768, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, pad_mode: str = "legacy"):
        super().__init__()
        if pad_mode not in ("legacy", "valid_prefix"):
            raise ValueError("pad_mode must be 'legacy' or 'valid_prefix'")
        # Lazy import lets BERT-only controls run without importing CUDA kernels.
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError(
                "The bermamba variant requires an installed compatible mamba_ssm."
            ) from exc
        self.fwd = Mamba(d_model=d_model, d_state=d_state,
                         d_conv=d_conv, expand=expand)
        self.bwd = Mamba(d_model=d_model, d_state=d_state,
                         d_conv=d_conv, expand=expand)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.pad_mode = pad_mode

    def forward(self, x: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        f_out = self.fwd(x)
        if self.pad_mode == "legacy":
            # This intentionally includes every padded position, as in cell 20.
            b_out = torch.flip(self.bwd(torch.flip(x, dims=[1])), dims=[1])
        else:
            if attention_mask is None:
                attention_mask = torch.ones(x.shape[:2], device=x.device,
                                            dtype=torch.long)
            reversed_x = _reverse_valid_prefix(x, attention_mask)
            b_out = _reverse_valid_prefix(self.bwd(reversed_x), attention_mask)
        cat_out = torch.cat([f_out, b_out], dim=-1)
        return F.silu(self.gate(cat_out)) * self.fusion(cat_out)


class BidirectionalMambaTailLayer(nn.Module):
    def __init__(self, d_model: int = 768, pad_mode: str = "legacy"):
        super().__init__()
        self.adapter = BottleneckRepresentationAdapter(d_model)
        self.bi_mamba = BiDirectionalMambaBlock(d_model, pad_mode=pad_mode)
        self.ln = nn.LayerNorm(d_model)
        self.dropout_rate = 0.1

    def forward(self, hidden: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        residual = hidden
        out = self.bi_mamba(self.adapter(hidden), attention_mask=attention_mask)
        out = F.dropout(out, p=self.dropout_rate, training=self.training)
        return self.ln(out + residual)


class AdapterTransformerTailLayer(nn.Module):
    """Random BertLayer after the common adapter and inside the common wrapper."""

    def __init__(self, config: BertConfig, bert_initializer):
        super().__init__()
        self.adapter = BottleneckRepresentationAdapter(config.hidden_size)
        self.transformer = BertLayer(config)
        # Match notebook cell 42's random-BERT initialization, not pretrained L7-12.
        self.transformer.apply(bert_initializer)
        self.ln = nn.LayerNorm(config.hidden_size)
        self.dropout_rate = 0.1

    def forward(self, hidden: torch.Tensor,
                additive_mask: torch.Tensor) -> torch.Tensor:
        residual = hidden
        out = _bert_layer_output(self.transformer, self.adapter(hidden), additive_mask)
        out = F.dropout(out, p=self.dropout_rate, training=self.training)
        return self.ln(out + residual)


class BertSixLayerPrefix(nn.Module):
    """Explicit pretrained embedding stack and lower six encoder layers."""

    def __init__(self, pretrained_bert: BertModel):
        super().__init__()
        if len(pretrained_bert.encoder.layer) < 6:
            raise ValueError("The pretrained BERT checkpoint must have at least six layers")
        self.embeddings = pretrained_bert.embeddings
        self.layers = nn.ModuleList(list(pretrained_bert.encoder.layer[:6]))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        additive_mask = _additive_bert_mask(attention_mask, hidden.dtype)
        for layer in self.layers:
            hidden = _bert_layer_output(layer, hidden, additive_mask)
        return hidden


class ArchitectureClassifier(nn.Module):
    """One explicit-prefix classifier API for all three matched-control variants.

    Parameters remain trainable throughout. Reset the caller's seed immediately
    before construction. Record that different tail constructors consume different
    RNG streams; this is not a promise of identical head initial weights.

    Call under autocast for mixed-precision execution (the source head uses float
    masks); ordinary float32 execution is also supported. No entropy file is read.
    """

    def __init__(self, variant: str = "bermamba",
                 pretrained_name_or_path: str = "bert-base-uncased",
                 local_files_only: bool = False,
                 cache_dir: Optional[str] = None,
                 mamba_pad_mode: str = "legacy",
                 retain_legacy_pooler: bool = True):
        super().__init__()
        if variant not in ARCHITECTURE_VARIANTS:
            raise ValueError("Unknown variant: {!r}; choose {}".format(
                variant, ARCHITECTURE_VARIANTS))
        if mamba_pad_mode not in ("legacy", "valid_prefix"):
            raise ValueError("mamba_pad_mode must be 'legacy' or 'valid_prefix'")

        load_kwargs = {"local_files_only": local_files_only}
        if cache_dir is not None:
            load_kwargs["cache_dir"] = cache_dir
        config = BertConfig.from_pretrained(pretrained_name_or_path, **load_kwargs)
        if config.hidden_size != 768 or config.num_hidden_layers < 6:
            raise ValueError("These source-matched controls require 768-wide BERT with >=6 layers")
        if config.is_decoder or getattr(config, "add_cross_attention", False):
            raise ValueError("Use a bidirectional encoder BERT checkpoint")
        # Explicit layer calls use eager additive masks. This avoids dependence
        # on BertModel's version-specific SDPA mask dispatch and layer wrapping.
        config._attn_implementation = "eager"
        base = BertModel.from_pretrained(pretrained_name_or_path, config=config,
                                         use_safetensors=True, **load_kwargs)
        self.variant = variant
        self.pretrained_name_or_path = str(pretrained_name_or_path)
        self.mamba_pad_mode = mamba_pad_mode
        self.config = copy.deepcopy(base.config)
        self.prefix = BertSixLayerPrefix(base)
        self.legacy_pooler = base.pooler if retain_legacy_pooler else None
        self.tail_layers = nn.ModuleList()

        if variant == "bermamba":
            for _ in range(6):
                self.tail_layers.append(BidirectionalMambaTailLayer(
                    d_model=768, pad_mode=mamba_pad_mode
                ))
        elif variant == "bert6_transformer6":
            tail_config = copy.deepcopy(base.config)
            tail_config._attn_implementation = "eager"
            for _ in range(6):
                self.tail_layers.append(AdapterTransformerTailLayer(
                    tail_config, base._init_weights
                ))

        self.enhancer = MultiPrototypeDecoupler(hidden_dim=768, num_prototypes=4,
                                                num_heads=8)
        self.classifier = RBFKANLayer(in_features=768, out_features=2, grid_size=5)
        # `base` is a local owner only. Its unused upper pretrained layers are
        # released after construction; no encoder.layer replacement is performed.

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, length>0]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")

        hidden = self.prefix(input_ids, attention_mask, token_type_ids)
        if self.variant == "bert6_transformer6":
            additive_mask = _additive_bert_mask(attention_mask, hidden.dtype)
            for layer in self.tail_layers:
                hidden = layer(hidden, additive_mask)
        elif self.variant == "bermamba":
            for layer in self.tail_layers:
                hidden = layer(hidden, attention_mask)
        if self.legacy_pooler is not None:
            # Original BertModel.forward computes this output even though the
            # classifier consumes only last_hidden_state. Preserve that branch.
            _legacy_pooled_output = self.legacy_pooler(hidden)
        features = self.enhancer(hidden, attention_mask)
        return self.classifier(features), features

    def architecture_metadata(self) -> Dict[str, object]:
        return {
            "variant": self.variant,
            "pretrained_name_or_path": self.pretrained_name_or_path,
            "weights_format": "safetensors",
            "pretrained_prefix_layers": 6,
            "random_tail_layers": len(self.tail_layers),
            "hidden_size": 768,
            "adapter_dimensions": [768, 384, 768] if self.tail_layers else None,
            "bert_attention_implementation": "eager",
            "mamba_d_state": 16 if self.variant == "bermamba" else None,
            "mamba_d_conv": 4 if self.variant == "bermamba" else None,
            "mamba_expand": 2 if self.variant == "bermamba" else None,
            "mamba_pad_mode": self.mamba_pad_mode if self.variant == "bermamba" else None,
            "legacy_full_sequence_reverse": self.variant == "bermamba" and
                                            self.mamba_pad_mode == "legacy",
            "mask_regularization": "standard_prng_dropout",
            "adapter_dropout": 0.1 if self.tail_layers else None,
            "outer_tail_dropout": 0.1 if self.tail_layers else None,
            "prototype_count": 4,
            "prototype_attention_heads": 8,
            "head_pooling": "mean_over_prototype_queries+masked_max+masked_mean",
            "kan_grid_size": 5,
            "kan_centers": [-2.0, -1.0, 0.0, 1.0, 2.0],
            "kan_rbf": "exp(-(x-center)^2); fixed unit width",
            "unused_legacy_bert_pooler_retained": self.legacy_pooler is not None,
            "legacy_pooler_output_computed_and_discarded": self.legacy_pooler is not None,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters()
                                         if p.requires_grad),
        }


class SupConLoss(nn.Module):
    """Cell-20 supervised contrastive objective with safe FP32 log arithmetic.

    The default temperature is 0.1, matching cell 20's actual train_model call.
    That notebook's class constructor default was 0.07, but training explicitly
    overrode it to 0.1. Its 1e-6 denominator/positive-count epsilons are preserved.
    Anchors without same-class peers are excluded. If none has a peer, a connected
    zero is returned so loss.backward() remains valid even for a singleton batch.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = float(temperature)
        self.eps = 1e-6

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("features must have shape [batch, feature_dimension]")
        labels = labels.reshape(-1).to(features.device)
        if labels.numel() != features.shape[0]:
            raise ValueError("one label is required per feature row")
        count = features.shape[0]
        if count < 2:
            return features.float().sum() * 0.0

        with torch.autocast(device_type=features.device.type, enabled=False):
            normalized = F.normalize(features.float(), dim=1)
            similarity = normalized @ normalized.T / self.temperature
            diagonal = torch.eye(count, device=features.device, dtype=torch.bool)
            positives = labels[:, None].eq(labels[None, :]) & (~diagonal)
            positive_counts = positives.sum(dim=1)
            valid_anchors = positive_counts > 0
            if not bool(valid_anchors.any()):
                return features.float().sum() * 0.0

            # Retain the source's detached row maximum including the diagonal.
            logits = similarity - similarity.max(dim=1, keepdim=True).values.detach()
            log_denom = torch.logsumexp(logits.masked_fill(diagonal, -torch.inf),
                                        dim=1, keepdim=True)
            # log(sum(exp(logits) excluding self) + 1e-6), without overflow.
            log_denom = torch.logaddexp(
                log_denom, logits.new_tensor(math.log(self.eps))
            )
            log_probability = logits - log_denom
            positive_log_probability = log_probability.masked_fill(~positives, 0.0).sum(dim=1)
            mean_positive = positive_log_probability / (positive_counts.float() + self.eps)
            return -mean_positive[valid_anchors].mean()


class AWP:
    """Cell-20 one-step parameter perturbation with guaranteed explicit restore.

    `optimizer` is accepted for compatibility but this helper never clears or steps
    it. Call attack_step() after the clean backward; add the adversarial backward
    without zero_grad(), and call restore() in finally BEFORE optimizer/scaler.step.
    The gradient-direction normalization permits the original GradScaler-scaled
    clean gradient. Non-finite/zero gradient norms are skipped. Clipping is the
    source's absolute +/-adv_eps parameter bound, not a new relative bound.
    """

    def __init__(self, model: nn.Module, optimizer=None, adv_lr: float = 1e-3,
                 adv_eps: float = 1e-3):
        if not math.isfinite(adv_lr) or adv_lr < 0:
            raise ValueError("adv_lr must be finite and nonnegative")
        if not math.isfinite(adv_eps) or adv_eps < 0:
            raise ValueError("adv_eps must be finite and nonnegative")
        self.model = model
        self.optimizer = optimizer
        self.adv_lr = float(adv_lr)
        self.adv_eps = float(adv_eps)
        self.backup = {}

    @torch.no_grad()
    def attack_step(self) -> int:
        if self.backup:
            raise RuntimeError("restore() must be called before another AWP attack")
        if self.adv_lr == 0 or self.adv_eps == 0:
            return 0
        eps = 1e-6
        for name, param in self.model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            grad = param.grad.detach()
            if grad.is_sparse:
                raise ValueError("This source-matched AWP helper expects dense gradients")
            norm_grad = torch.linalg.vector_norm(grad.float())
            norm_weight = torch.linalg.vector_norm(param.detach().float())
            if not bool(torch.isfinite(norm_grad) & torch.isfinite(norm_weight)):
                continue
            if float(norm_grad) == 0.0:
                continue
            self.backup[name] = param.detach().clone()
            step = grad * (self.adv_lr * (norm_weight + eps) / (norm_grad + eps))
            param.add_(step.to(dtype=param.dtype))
            lower = self.backup[name] - self.adv_eps
            upper = self.backup[name] + self.adv_eps
            param.copy_(torch.maximum(torch.minimum(param, upper), lower))
        return len(self.backup)

    @torch.no_grad()
    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])
        self.backup.clear()



if __name__ == "__main__":
    run_experiment()
'''

GOSSIPCOP_SOURCE = r'''import os
# 禁用 Tokenizers 并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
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
REAL_PATH = '/kaggle/input/realgossipcop/gossipcop_real.csv'
FAKE_PATH = '/kaggle/input/fakegossipcop/gossipcop_fake.csv'

MAX_LEN = 64        # 探针显示 99% 样本长度 < 31，64 已经绝对安全
BATCH_SIZE = 64     # MAX_LEN 减半，Batch Size 拉高以加速并平滑梯度
EPOCHS = 10         # 修改为 10 轮以充分挖掘模型上限
TEST_SEEDS = [42, 4, 1314, 999, 2024]

# ========================
# 1. 基础组件 (物理真随机熵源与环境配置)
# ========================
try:
    from mamba_ssm import Mamba
    print(f"✓ Mamba-ssm imported successfully. (Torch: {torch.__version__})")
except ImportError:
    print("❌ Error: mamba-ssm not found.")
    sys.exit(1)

warnings.filterwarnings("ignore")

# 离线物理真随机数源 
class TRNGSource:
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
                print(f"⚛️ TRNG Source Loaded: {self.file_size / 1024 / 1024:.2f} MB")
            except:
                self.buffer = None
                print("⚠️ Warning: Failed to load TRNG Source.")
    
    def get_uniform(self, shape, device='cpu'):
        if self.buffer is None:
            return torch.rand(shape, device=device)
        num = np.prod(shape)
        if self.ptr + num > self.file_size:
            self.ptr = 0
        data = self.buffer[self.ptr : self.ptr + num]
        self.ptr += num
        return torch.from_numpy((data.astype(np.float32) + 0.5) / 256.0).view(shape).to(device)

ENTROPY_PATH = '/kaggle/input/quantum/offline_entropy.bin' 
trng_source = TRNGSource(ENTROPY_PATH)
if trng_source.buffer is None or trng_source.file_size < 32 * 128 * 768:
    raise RuntimeError(f"Cannot read enough bytes from the configured entropy file {ENTROPY_PATH}")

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
        self.bert = BertModel.from_pretrained("bert-base-uncased")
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
    
    best_f1 = 0.0
    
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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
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
        model_save_path = os.path.join(SUPPLEMENT_CHECKPOINT_DIR, f'best_bermamba_gossipcop_seed_{seed}.pth')
        train_model(model, train_dl, val_dl, class_weights, epochs=EPOCHS, save_path=model_save_path)
        
        # 6. 测试环节
        print(f"\n🏁 FINAL TEST RESULTS FOR SEED {seed}:")
        model.load_state_dict(torch.load(model_save_path))
        test_acc, test_f1, test_auc = evaluate(model, test_dl, device, print_report=True)
        
        all_test_acc.append(test_acc)
        all_test_f1.append(test_f1)
        all_test_auc.append(test_auc)
        os.remove(model_save_path)
        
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
'''


STAGES = {
    '00_main_weights': ('main_weights', MAIN_SOURCE, MAIN_SEEDS, POLITIFACT_FILES + (ENTROPY_FILE,)),
    '01_mask_file': ('mask_comparison', LEGACY_FILE_SOURCE, MASK_SEEDS, POLITIFACT_FILES + (ENTROPY_FILE,)),
    '02_mask_prng': ('mask_comparison', LEGACY_PRNG_SOURCE, MASK_SEEDS, POLITIFACT_FILES),
    '03_bridge_width': ('bridge_width', BRIDGE_SOURCE, NOTEBOOK_CONTROL_SEEDS, POLITIFACT_FILES),
    '04_mamba1_vs_mamba2': ('mamba1_vs_mamba2', MAMBA2_SOURCE, NOTEBOOK_CONTROL_SEEDS, POLITIFACT_FILES),
    '05_tail_depth_4_and_8': ('tail_depth', DEPTH_SOURCE, NOTEBOOK_CONTROL_SEEDS, POLITIFACT_FILES),
    '06_tail_depth_6': ('tail_depth', TRANSFORMER6_SOURCE, MASK_SEEDS, POLITIFACT_FILES),
    '07_gossipcop': ('gossipcop', GOSSIPCOP_SOURCE, NOTEBOOK_CONTROL_SEEDS, GOSSIPCOP_FILES + (ENTROPY_FILE,)),
}

REFERENCE_STAGES = {'03_bridge_width', '04_mamba1_vs_mamba2', '05_tail_depth_4_and_8'}
MAIN_STAGE = '00_main_weights'


def weights_path(directory, seed):
    return directory / f'best_model_politifact_seed_{seed}.pth'


def save_main_checkpoint(state, filename):
    import torch

    path = Path(filename)
    temporary = path.with_suffix('.pth.tmp')
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Latest BerMamba weights saved: {path.resolve()}', flush=True)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_seeds(values, expected, runs_per_seed=1):
    observed = sorted(int(seed) for seed in values)
    if observed != sorted(expected * runs_per_seed):
        raise RuntimeError(f'Incomplete stage. Expected {expected} with {runs_per_seed} rows per seed; found {observed}.')


def record_mask_or_gossip_metrics(stage, directory, env, seeds):
    if stage == '07_gossipcop':
        values = zip(env['all_test_acc'], env['all_test_f1'], env['all_test_auc'], strict=True)
        rows = [{'seed': seed, 'accuracy': float(acc), 'macro_f1': float(f1), 'auc': float(auc)}
                for seed, (acc, f1, auc) in zip(seeds, values, strict=True)]
    else:
        values = zip(env['all_f1_scores'], env['all_auc_scores'], strict=True)
        rows = [{'seed': seed, 'weighted_f1': float(f1), 'auc': float(auc)}
                for seed, (f1, auc) in zip(seeds, values, strict=True)]
    verify_seeds([row['seed'] for row in rows], seeds)
    write_csv(directory / 'seed_results.csv', rows)
    summary = {}
    for name in rows[0]:
        if name == 'seed':
            continue
        numbers = [row[name] for row in rows]
        summary[name] = {'mean': statistics.fmean(numbers), 'population_sd': statistics.pstdev(numbers)}
    write_json(directory / 'summary.json', {'seed_order': list(seeds), **summary})


def stage_outputs(stage, directory, env, seeds):
    if stage in {'01_mask_file', '02_mask_prng', '07_gossipcop'}:
        record_mask_or_gossip_metrics(stage, directory, env, seeds)
        outputs = [directory / 'seed_results.csv', directory / 'summary.json']
    elif stage in REFERENCE_STAGES:
        expected_rows = 5 if stage == '05_tail_depth_4_and_8' else 2
        verify_seeds(env['result_df']['seed'], seeds, runs_per_seed=expected_rows)
        outputs = sorted((directory / env['OUTPUT_DIR']).glob('*.csv'))
        if not outputs:
            raise FileNotFoundError('The original notebook stage did not produce its result CSV files.')
    elif stage == '06_tail_depth_6':
        control = directory / '04_bert6_transformer6_control'
        summary = json.loads((control / 'summary.json').read_text(encoding='utf-8'))
        verify_seeds(summary['seeds'], seeds)
        if summary['n_seeds'] != len(seeds):
            raise RuntimeError('The 6+6 Transformer control did not finish all five seeds.')
        outputs = [control / 'summary.json', control / 'seed_results.csv']
    else:
        outputs = [directory / 'seed_results.csv', directory / 'summary.csv']
        with outputs[0].open(encoding='utf-8', newline='') as stream:
            verify_seeds([row['seed'] for row in csv.DictReader(stream)], seeds)

    if stage == MAIN_STAGE:
        outputs += [weights_path(directory, seed) for seed in seeds]
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty stage output: {path}')
    return outputs


def signature(stage, reference=None):
    _, source, seeds, _ = STAGES[stage]
    if stage in REFERENCE_STAGES:
        source += LEGACY_PRNG_SOURCE
    material = (stage, source, seeds, str(reference) if reference else None)
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode('utf-8')).hexdigest()


def completed_directory(stage, reference=None):
    parent = OUTPUT_ROOT / stage
    marker = parent / 'completed.json'
    if not marker.is_file():
        return None
    saved = json.loads(marker.read_text(encoding='utf-8'))
    if saved.get('signature') != signature(stage, reference):
        return None
    directory = (parent / saved['run_directory']).resolve()
    if not directory.is_relative_to(parent.resolve()) or not saved['files']:
        return None
    for relative in saved['files']:
        path = directory / relative
        if not path.is_file() or path.stat().st_size == 0:
            return None
    return directory


@contextmanager
def working_directory(path):
    before = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


def execute_stage(stage, directory, reference):
    import torch

    _, source, seeds, requirements = STAGES[stage]
    for path in requirements:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'{stage} requires Kaggle input {path}')

    # 依赖权重的补充实验读取主训练阶段保存的 state dict。
    env = {'__name__': '__main__', 'save_main_checkpoint': save_main_checkpoint}
    scratch_root = '/tmp' if os.name == 'posix' else None
    scratch = (nullcontext(None) if stage == MAIN_STAGE else
               tempfile.TemporaryDirectory(prefix=f'bermamba_{stage}_', dir=scratch_root))
    try:
        with scratch as checkpoint_directory, working_directory(directory):
            if checkpoint_directory is not None:
                env['SUPPLEMENT_CHECKPOINT_DIR'] = checkpoint_directory
            if reference is not None:
                env['BERMAMBA_REFERENCE_DIR'] = reference
                marker = '\nif __name__ == "__main__":'
                trainer, found, _ = LEGACY_PRNG_SOURCE.partition(marker)
                if not found:
                    raise RuntimeError('Could not isolate the notebook Cell 21 helpers.')
                exec(compile(trainer, '<notebook_cell_21_helpers>', 'exec'), env)
            exec(compile(source, f'<{stage}>', 'exec'), env)
            return stage_outputs(stage, directory, env, seeds)
    finally:
        env.clear()
        gc.collect()
        torch.cuda.empty_cache()


def run_stage(stage):
    reference = None
    if stage in REFERENCE_STAGES:
        reference = completed_directory(MAIN_STAGE)
        if reference is None:
            raise RuntimeError('Run main_weights first to create the five main BerMamba checkpoints.')
    done = completed_directory(stage, reference)
    if done is not None:
        print(f'Already complete: {stage} | {done}', flush=True)
        return

    parent = OUTPUT_ROOT / stage
    parent.mkdir(parents=True, exist_ok=True)
    if stage == '06_tail_depth_6':
        directory = parent / signature(stage, reference)[:12]
        directory.mkdir(exist_ok=True)
    else:
        directory = Path(tempfile.mkdtemp(prefix='run_', dir=parent))
    print(f'\n===== {stage} | seeds={list(STAGES[stage][2])} | output={directory} =====', flush=True)
    if reference is not None:
        print(f'Main BerMamba reference: {reference}', flush=True)
    files = execute_stage(stage, directory, reference)
    write_json(parent / 'completed.json', {'signature': signature(stage, reference),
                                           'seed_order': STAGES[stage][2], 'run_directory': directory.name,
                                           'reference': str(reference) if reference else None,
                                           'files': [path.relative_to(directory).as_posix() for path in files]})
    print(f'Completed: {stage} | {directory}', flush=True)


def save_mask_comparison():
    file_dir = completed_directory('01_mask_file')
    prng_dir = completed_directory('02_mask_prng')
    if file_dir is None or prng_dir is None:
        return
    combined = []
    for name, directory in (('file_backed', file_dir), ('prng', prng_dir)):
        with (directory / 'seed_results.csv').open(encoding='utf-8', newline='') as stream:
            combined.extend({'mask': name, 'seed': row['seed'], 'auc': row['auc']} for row in csv.DictReader(stream))
    write_csv(OUTPUT_ROOT / 'mask_comparison_auc_by_seed.csv', combined)


def run_all():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Enable a CUDA GPU in Kaggle before running this script.')
    valid_groups = {item[0] for item in STAGES.values()}
    invalid_groups = set(RUN_GROUPS) - valid_groups
    if invalid_groups or not RUN_GROUPS:
        raise ValueError(f'Choose RUN_GROUPS from {sorted(valid_groups)}; invalid={sorted(invalid_groups)}.')
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    for stage, (group, _, _, _) in STAGES.items():
        if group in RUN_GROUPS:
            try:
                run_stage(stage)
            except (Exception, SystemExit) as error:
                failures.append((stage, str(error)))
                traceback.print_exc()
    save_mask_comparison()

    latest = completed_directory(MAIN_STAGE)
    if latest is not None:
        print('\nLatest BerMamba best-validation weights:')
        for seed in MAIN_SEEDS:
            print(weights_path(latest, seed))
    if failures:
        raise RuntimeError(f'Unfinished stages: {failures}. See the exceptions above. Output root: {OUTPUT_ROOT}')
    print(f'All requested stages completed. Output root: {OUTPUT_ROOT}', flush=True)


if __name__ == '__main__':
    run_all()
