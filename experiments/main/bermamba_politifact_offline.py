"""Current five-seed, file-backed BerMamba experiment on PolitiFact."""

import os

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
BERT_MODEL = os.environ.get("BERMAMBA_BERT_MODEL", "bert-base-uncased")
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
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
import warnings

# ========================
# 1. 基础组件 (物理真随机熵源与环境配置)
# ========================
from mamba_ssm import Mamba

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
ENTROPY_PATH = Path(os.environ.get("BERMAMBA_ENTROPY_FILE", DATA_DIR / "offline_entropy.bin"))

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
# See README.md and docs/third_party/SupContrast-LICENSE.txt for Supervised Contrastive Learning references.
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
        self.bert = BertModel.from_pretrained(BERT_MODEL, use_safetensors=True)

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
def load_and_process_data(random_seed, *, include_original_train=False):
    real_path = DATA_DIR / "politifact" / "politifact_real.csv"
    fake_path = DATA_DIR / "politifact" / "politifact_fake.csv"

    if not os.path.exists(real_path) or not os.path.exists(fake_path):
        raise FileNotFoundError(f'Prepare both PolitiFact inputs: {real_path} and {fake_path}')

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

    partitions = (train_df, val_df, test_df, class_weights)
    return (*partitions, original_train) if include_original_train else partitions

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

# The reported model is the baseline; optional cue and rewrite-training switches are off.
VARIANTS = {
    'baseline': (False, 0.0, False),
}
REPORT_METRICS = ('accuracy', 'macro_f1', 'macro_precision', 'macro_recall',
                  'weighted_f1', 'auc_real_positive', 'fake_recall')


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
        'macro_precision': float(precision_score(labels, predictions, labels=[0, 1], average='macro', zero_division=0)),
        'macro_recall': float(recall_score(labels, predictions, labels=[0, 1], average='macro', zero_division=0)),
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


def train_model(model, train_loader, val_loader, class_weights, kl_weight, *, checkpoint_path=None):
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
    if checkpoint_path is not None:
        temporary_path = checkpoint_path.with_suffix('.pth.tmp')
        torch.save(best_weights, temporary_path)
        os.replace(temporary_path, checkpoint_path)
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
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
    trng_source = TRNGSource(ENTROPY_PATH)
    if trng_source.buffer is None or trng_source.file_size < BATCH_SIZE * MAX_LENGTH * 768:
        raise ValueError(f'The file-backed protocol requires a readable entropy file with at least one full mask: {ENTROPY_PATH}')
    mask_mode = 'file-backed'
    run_dir = OUTPUT_DIR / 'bermamba_politifact_offline'
    run_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoints = os.environ.get('BERMAMBA_SAVE_CHECKPOINTS', '1') != '0'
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
        train, val, test, class_weights, original_train = load_and_process_data(
            random_seed=seed, include_original_train=True
        )
        split_counts = len(original_train), len(val), len(test)
        if split_counts != (786, 98, 99):
            raise ValueError(f'PolitiFact split sizes for seed {seed}: {split_counts}, expected (786, 98, 99)')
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
            checkpoint_path = run_dir / f'best_model_politifact_seed_{seed}.pth' if save_checkpoints else None
            best_epoch, best_val = train_model(
                model, train_loader, val_loader, class_weights, kl_weight, checkpoint_path=checkpoint_path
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
                         'checkpoint': checkpoint_path.name if checkpoint_path else '',
                         **metrics, **stability})
            pd.DataFrame(rows).to_csv(run_dir / 'seed_results.csv', index=False)
            del model
            if device == 'cuda':
                torch.cuda.empty_cache()

    results = pd.DataFrame(rows)
    print('\n===== Per-seed results =====')
    print(results.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    measures = (*REPORT_METRICS, 'rewrite_flip_rate', 'rewrite_mean_abs_p_shift')
    stats = results[list(measures)]
    pd.DataFrame({'mean': stats.mean(), 'population_sd': stats.std(ddof=0)}).to_csv(run_dir / 'summary.csv')
    print('\n===== Mean ± population SD (ddof=0) =====')
    for variant, group in results.groupby('variant', sort=False):
        print(variant, '|', ' | '.join(f'{col}={group[col].mean():.6f}±{group[col].std(ddof=0):.6f}' for col in measures))


if __name__ == '__main__':
    run_experiment()
