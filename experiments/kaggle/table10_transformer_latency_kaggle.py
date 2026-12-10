"""PolitiFact Table 10 Panel A | random Transformer-tail controls.

Paste the full file into a Kaggle cell with a GPU and the original PolitiFact CSVs.
Default: train and benchmark 6+6 for five seeds. Use KEEP_BERT_LAYERS = (4, 6, 8)
to rerun all three rows on the same GPU session. No Mamba cells are needed.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import json
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import transformers
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import BertModel, BertTokenizer, get_cosine_schedule_with_warmup
from transformers.models.bert.modeling_bert import BertLayer


KEEP_BERT_LAYERS = (6,)  # Set (4, 6, 8) for all three rows.
SEEDS = (42, 4, 1314, 999, 2024)
POLITIFACT_DIR = Path("/kaggle/input/politifact")
BERT_CHECKPOINT = "bert-base-uncased"
OUTPUT_ROOT = Path("/kaggle/working/table10_transformer_latency")
EPOCHS = 10
BATCH_SIZE = 32
WARMUP = 10
REPEATS = 30
DEVICE = torch.device("cuda")
EXPECTED_PARAMETERS = 113_628_677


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


def load_and_process_data(random_seed, real_path, fake_path):
    print(f"Loading PolitiFact | seed={random_seed}", flush=True)
    real_df = pd.read_csv(real_path)[['title']].dropna().copy(); real_df['label'] = 1
    fake_df = pd.read_csv(fake_path)[['title']].dropna().copy(); fake_df['label'] = 0
    df = pd.concat([real_df, fake_df], ignore_index=True)
    df.drop_duplicates(subset=['title'], inplace=True)

    train_df, temp = train_test_split(df, test_size=0.2, random_state=random_seed, stratify=df['label'])
    val_df, test_df = train_test_split(temp, test_size=0.5, random_state=random_seed, stratify=temp['label'])

    sizes = (len(train_df), len(val_df), len(test_df))
    test_support = test_df["label"].value_counts().to_dict()
    if sizes != (786, 98, 99) or test_support != {0: 43, 1: 56}:
        raise ValueError(f"Unexpected PolitiFact splits {sizes} or test support {test_support}.")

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
    best_epoch = None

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
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)

    if best_epoch is None:
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    return best_epoch, best_f1


class TransformerTailControl(nn.Module):
    def __init__(self, keep_bert_layers):
        super().__init__()
        self.bert = BertModel.from_pretrained(BERT_CHECKPOINT, use_safetensors=True)

        for idx in range(keep_bert_layers, 12):
            random_layer = BertLayer(self.bert.config)
            random_layer.apply(self.bert._init_weights)
            self.bert.encoder.layer[idx] = random_layer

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


def measure_latency_n1(model, dataset, warmup=WARMUP, repeat=REPEATS):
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


def find_dataset_paths():
    names = ("politifact_real.csv", "politifact_fake.csv")
    original_paths = tuple(POLITIFACT_DIR / name for name in names)
    if all(path.is_file() for path in original_paths):
        return original_paths

    candidates = sorted(
        path.parent for path in Path("/kaggle/input").rglob(names[0])
        if (path.parent / names[1]).is_file()
    )
    if len(candidates) == 1:
        return tuple(candidates[0] / name for name in names)
    raise FileNotFoundError(
        f"Set POLITIFACT_DIR to the directory containing both CSV files. Found: {candidates}"
    )


def cleanup_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.synchronize()


def train_and_measure(seed, keep, train_loader, val_loader, test_loader, class_weights, checkpoint):
    cleanup_cuda()
    set_seed(seed)
    model = TransformerTailControl(keep).to(DEVICE)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if total != EXPECTED_PARAMETERS or trainable != EXPECTED_PARAMETERS - 5:
        raise RuntimeError(f"Unexpected architecture: total={total:,}, trainable={trainable:,}.")

    variant = f"{keep}+{12 - keep}"
    backend = model.bert.config._attn_implementation
    print(
        f"\n===== {variant} | seed={seed} | parameters={total:,} | "
        f"attention={backend} =====",
        flush=True,
    )
    best_epoch, best_val_f1 = train_model(
        model, train_loader, val_loader, class_weights, epochs=EPOCHS, save_path=checkpoint
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    metrics = evaluate_metrics(model, test_loader)
    latency = measure_latency_n1(model, test_loader.dataset)
    if not np.isfinite(latency) or latency <= 0 or not all(np.isfinite(x) for x in metrics.values()):
        raise RuntimeError(f"Non-finite result for {variant}, seed={seed}: {metrics}, {latency} ms")

    print(
        f"TEST | {variant} | seed={seed} | n={len(test_loader.dataset)} | "
        f"best_epoch={best_epoch} | Acc={metrics['accuracy']:.6f} | "
        f"M-F1={metrics['macro_f1']:.6f} | AUC={metrics['auc']:.6f} | "
        f"latency_N1_ms={latency:.6f}",
        flush=True,
    )
    return {
        "variant": variant,
        "seed": seed,
        "pretrained_bert_layers": keep,
        "random_transformer_layers": 12 - keep,
        "parameters": total,
        "trainable_parameters": trainable,
        "attention_backend": backend,
        "best_epoch": best_epoch,
        "best_val_weighted_f1": best_val_f1,
        "test_n": len(test_loader.dataset),
        "latency_ms_N1": latency,
        **metrics,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU before running this cell.")
    if (not KEEP_BERT_LAYERS or len(set(KEEP_BERT_LAYERS)) != len(KEEP_BERT_LAYERS)
            or any(keep not in (4, 6, 8) for keep in KEEP_BERT_LAYERS)):
        raise ValueError("KEEP_BERT_LAYERS must choose distinct values from 4, 6, and 8.")

    real_path, fake_path = find_dataset_paths()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=OUTPUT_ROOT))
    metadata = {
        "gpu": torch.cuda.get_device_name(DEVICE),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "keep_bert_layers": KEEP_BERT_LAYERS,
        "seeds": SEEDS,
        "bert_checkpoint": BERT_CHECKPOINT,
        "attention_backend_selection": "Transformers automatic",
        "real_csv": str(real_path),
        "fake_csv": str(fake_path),
        "training_epochs": EPOCHS,
        "training_batch_size": BATCH_SIZE,
        "selection": "highest validation weighted F1; first epoch wins ties",
        "latency_batch_size": 1,
        "max_length": 128,
        "latency_precision": "CUDA FP16 autocast",
        "warmup_forwards": WARMUP,
        "timed_forwards": REPEATS,
        "summary_sd_ddof": 1,
    }
    print(json.dumps(metadata, indent=2), flush=True)
    print(f"Output: {run_dir}", flush=True)
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer.from_pretrained(BERT_CHECKPOINT)
    rows = []

    with tempfile.TemporaryDirectory(prefix="table10_transformer_ckpt_") as scratch:
        for seed in SEEDS:
            set_seed(seed)
            train, val, test, class_weights = load_and_process_data(seed, real_path, fake_path)
            train_loader = DataLoader(NewsDataset(train, tokenizer), batch_size=BATCH_SIZE,
                                      shuffle=True, num_workers=0)
            val_loader = DataLoader(NewsDataset(val, tokenizer), batch_size=BATCH_SIZE,
                                    shuffle=False, num_workers=0)
            test_loader = DataLoader(NewsDataset(test, tokenizer), batch_size=BATCH_SIZE,
                                     shuffle=False, num_workers=0)
            print(f"Data | seed={seed} | train={len(train)} | val={len(val)} | test={len(test)} | "
                  f"class_weights={class_weights.tolist()}", flush=True)

            for keep in KEEP_BERT_LAYERS:
                checkpoint = Path(scratch) / f"seed_{seed}_keep_{keep}.pth"
                try:
                    row = train_and_measure(
                        seed, keep, train_loader, val_loader, test_loader, class_weights, checkpoint
                    )
                finally:
                    checkpoint.unlink(missing_ok=True)
                    cleanup_cuda()
                rows.append(row)
                pd.DataFrame(rows).to_csv(run_dir / "per_seed.csv", index=False)

    records = pd.DataFrame(rows)
    summary = []
    for variant, group in records.groupby("variant", sort=True):
        if set(group["seed"]) != set(SEEDS) or len(group) != len(SEEDS):
            raise RuntimeError(f"Incomplete or duplicate seed results for {variant}.")
        if group["attention_backend"].nunique(dropna=False) != 1:
            raise RuntimeError(f"Attention backend changed across runs for {variant}.")
        result = {"variant": variant, "n_seeds": len(group), "parameters": int(group["parameters"].iloc[0])}
        for metric in ("latency_ms_N1", "accuracy", "macro_f1", "auc"):
            result[f"{metric}_mean"] = group[metric].mean()
            result[f"{metric}_sample_sd"] = group[metric].std(ddof=1)
        summary.append(result)
        print(
            f"TABLE 10 | {variant} | {result['parameters'] / 1e6:.2f}M | "
            f"latency={result['latency_ms_N1_mean']:.2f} ± {result['latency_ms_N1_sample_sd']:.2f} ms | "
            f"M-F1={result['macro_f1_mean']:.4f} ± {result['macro_f1_sample_sd']:.4f} | "
            f"AUC={result['auc_mean']:.4f}",
            flush=True,
        )
    pd.DataFrame(summary).to_csv(run_dir / "summary.csv", index=False)
    print(f"Saved per_seed.csv, summary.csv and run_metadata.json to {run_dir}", flush=True)


if __name__ == "__main__":
    main()
