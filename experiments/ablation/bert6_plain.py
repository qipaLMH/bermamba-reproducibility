"""Five-seed plain BERT6 from revision experiment 03."""

VARIANT = "bert6_plain"
EXPERIMENT = "03_bert6_plain_5seeds"
CHECKPOINT = "google-bert/bert-base-uncased"
WEIGHTS_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
EXPECTED_COUNTS = (983, 557, 426)
CONFIG = {'kind': 'supplementary_plain_baseline',
 'protocol_version': 'plain_bert6_noaug_ce_5seeds_v1',
 'seeds': [42, 2024, 1314, 999, 1234],
 'epochs': 10,
 'max_length': 128,
 'batch_size': 32,
 'learning_rate': 2e-05,
 'weight_decay': 0.01,
 'schedule': 'cosine',
 'amp': True,
 'clip_norm': None,
 'selection': 'validation_weighted_f1',
 'augmentation_passes': 0,
 'class_weighting': False,
 'label_smoothing': 0.0,
 'scl_weight': 0.0,
 'awp_start_epoch': None,
 'save_resume': True,
 'resume': True,
 'rerun_completed': False,
 'keep_best_weights': True}

SHARED_TRAINING_CODE_SHA256 = 'f5e35859f7edc7cc7c34ca61821839bc003a3783b16aea7847da1428d7e53f66'
import os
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
SCRIPT_BUILD_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("BERMAMBA_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs")) / "ablation"
REAL_CSV = DATA_DIR / "politifact" / "politifact_real.csv"
FAKE_CSV = DATA_DIR / "politifact" / "politifact_fake.csv"
from contextlib import redirect_stdout, redirect_stderr
from importlib import metadata as import_metadata
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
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
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(json_ready(data), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def atomic_csv(path, frame):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    frame.to_csv(temp, index=False, encoding='utf-8-sig')
    os.replace(temp, path)

def atomic_torch(path, data):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(data, temp)
    os.replace(temp, path)

def digest(value):
    content = json.dumps(json_ready(value), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(content.encode('utf-8')).hexdigest()

def resolve_csv(explicit, filename):
    if not explicit.is_file():
        raise FileNotFoundError(f"Missing {filename}: {explicit}. Run tools/prepare_data.py first.")
    return explicit


def prepare_title_pool(real_path, fake_path, expected_counts=(983, 557, 426)):
    """Cell20/28 order: Real first, Fake second, dropna, exact-title keep-first.

    Do NOT normalize whitespace/case, remove prefixes, sort, augment, or adjust
    the number of test samples by deleting rows. Canonical split label: Fake0/Real1.
    """
    parts = []
    for path, label, source in [(real_path, 1, 'Real'), (fake_path, 0, 'Fake')]:
        frame = pd.read_csv(path)
        if 'title' not in frame:
            raise ValueError(f"Missing 'title' column: {path}")
        part = frame[['title']].dropna().copy()
        part['title'] = part['title'].astype(str)
        part['canonical_label'] = label
        part['source_class'] = source
        part['source_row'] = part.index
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    conflicts = raw.groupby('title', sort=False)['canonical_label'].nunique()
    conflict_titles = conflicts[conflicts > 1].index
    conflict_rows = raw[raw['title'].isin(conflict_titles)].copy()
    clean = raw.drop_duplicates('title', keep='first').reset_index(drop=True)
    clean['sample_id'] = clean['title'].map(lambda title: hashlib.sha256(title.encode('utf-8')).hexdigest())
    counts = (len(clean), int((clean.canonical_label == 1).sum()), int((clean.canonical_label == 0).sum()))
    if expected_counts is not None and tuple(counts) != tuple(expected_counts):
        raise ValueError(f'Expected (total, Real, Fake)={expected_counts}; found {counts}. Check that the original PolitiFact CSVs are attached. No rows will be invented or trimmed to force test n=99.')
    fingerprint = digest(clean[['sample_id', 'canonical_label']].to_dict('records'))
    info = {'counts_total_real_fake': counts, 'raw_nonmissing_rows': len(raw), 'removed_exact_duplicates': len(raw) - len(clean), 'conflicting_title_count': len(conflict_titles), 'duplicate_policy': 'exact_title_keep_first_real_then_fake', 'pool_sha256': fingerprint}
    return (clean, conflict_rows, info)

def split_title_pool(pool, seed):
    train, temp = train_test_split(pool, test_size=0.2, random_state=seed, stratify=pool['canonical_label'])
    val, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp['canonical_label'])
    splits = {'train': train.reset_index(drop=True), 'validation': val.reset_index(drop=True), 'test': test.reset_index(drop=True)}
    if len(pool) == 983 and tuple((len(splits[k]) for k in splits)) != (786, 98, 99):
        raise AssertionError('Unexpected split sizes; refusing to crop the test set.')
    id_sets = [set(frame.sample_id) for frame in splits.values()]
    if any((id_sets[i] & id_sets[j] for i in range(3) for j in range(i))):
        raise AssertionError('Title overlap between raw train/validation/test.')
    split_hash = digest({k: v[['sample_id', 'canonical_label']].to_dict('records') for k, v in splits.items()})
    return (splits, split_hash)

def compute_metrics(y_true, y_pred, p_fake, fake_index):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p_fake = np.asarray(p_fake, dtype=float)
    if len(y_true) == 0 or not len(y_true) == len(y_pred) == len(p_fake):
        raise ValueError('Prediction lengths are inconsistent.')
    if not np.isfinite(p_fake).all() or ((p_fake < 0) | (p_fake > 1)).any():
        raise ValueError('Non-finite or invalid probabilities.')
    names = ['Fake', 'Real'] if fake_index == 0 else ['Real', 'Fake']
    result = {'n': len(y_true), 'accuracy': accuracy_score(y_true, y_pred), 'macro_f1': f1_score(y_true, y_pred, labels=[0, 1], average='macro', zero_division=0), 'weighted_f1': f1_score(y_true, y_pred, labels=[0, 1], average='weighted', zero_division=0), 'auc_fake_positive': roc_auc_score((y_true == fake_index).astype(int), p_fake), 'ap_fake_positive': average_precision_score((y_true == fake_index).astype(int), p_fake), 'confusion_matrix_label_order': names, 'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(), 'class_report': classification_report(y_true, y_pred, labels=[0, 1], target_names=names, output_dict=True, zero_division=0)}
    if result['macro_f1'] > result['accuracy'] + 1e-12:
        raise AssertionError('Binary macro-F1 exceeds accuracy; inspect evaluation.')
    return json_ready(result)

class EncodedTitleDataset(Dataset):

    def __init__(self, frame, tokenizer, max_length, fake_index):
        self.frame = frame.reset_index(drop=True).copy()
        self.encoded = tokenizer(self.frame.title.tolist(), add_special_tokens=True, truncation=True, padding='max_length', max_length=max_length, return_tensors='pt')
        if (self.encoded['attention_mask'].sum(dim=1) == 0).any():
            raise ValueError('Tokenizer produced an empty title; no samples were dropped.')
        canonical = self.frame.canonical_label.to_numpy(dtype=int)
        self.labels = torch.tensor(canonical if fake_index == 0 else 1 - canonical, dtype=torch.long)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        batch = {k: v[index] for k, v in self.encoded.items() if k in ('input_ids', 'attention_mask', 'token_type_ids')}
        batch['labels'] = self.labels[index]
        return batch

class Tee:

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

def software_environment():
    versions = {}
    for package in ['torch', 'transformers', 'numpy', 'pandas', 'scikit-learn', 'tokenizers']:
        try:
            versions[package] = import_metadata.version(package)
        except import_metadata.PackageNotFoundError:
            versions[package] = None
    return {'python': platform.python_version(), 'packages': versions, 'torch_cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory, 'seed_caveat': 'Fixed RNG seeds alone do not guarantee bitwise-identical CUDA results.'}

def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}

def evaluate_model(model, loader, criterion, device, amp, fake_index):
    model.eval()
    losses = []
    truth = []
    pred = []
    probabilities = []
    with torch.no_grad():
        for raw in loader:
            batch = move_batch(raw, device)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                logits, _ = forward_batch(model, batch)
                loss = criterion(logits, batch['labels'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite evaluation loss.')
            probs = torch.softmax(logits.float(), dim=-1)
            losses.append(float(loss.item()))
            truth.extend(batch['labels'].cpu().tolist())
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
            probabilities.extend(probs.cpu().tolist())
    probabilities = np.asarray(probabilities)
    scores = compute_metrics(truth, pred, probabilities[:, fake_index], fake_index)
    scores['mean_batch_loss'] = float(np.mean(losses))
    return (scores, np.asarray(truth), np.asarray(pred), probabilities)

def cpu_model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def capture_rng(generator):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(), 'loader': generator.get_state()}

def restore_rng(rng, generator):
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    torch.cuda.set_rng_state_all(rng['cuda'])
    generator.set_state(rng['loader'])

def run_one_seed(pool, conflicts, pool_info, seed):
    device = torch.device('cuda:0')
    seed_everything(seed)
    splits, split_hash = split_title_pool(pool, seed)
    fake_index = 0
    train = splits['train'].copy()
    train_hash = digest(train[['sample_id', 'canonical_label']].to_dict('records'))
    run_config = {k: v for k, v in CONFIG.items() if k not in ('seeds', 'resume', 'rerun_completed', 'keep_best_weights', 'save_resume')}
    run_config.update({'seed': seed, 'variant': VARIANT, 'fake_label': fake_index, 'real_label': 1 - fake_index, 'split_sha256': split_hash, 'train_after_augmentation_sha256': train_hash, 'pool_sha256': pool_info['pool_sha256'], 'script_build_sha256': SCRIPT_BUILD_SHA256, 'shared_training_code_sha256': SHARED_TRAINING_CODE_SHA256})
    run_id = digest(run_config)
    run_dir = Path(OUTPUT_ROOT) / EXPERIMENT / f'seed_{seed}' / run_id[:12]
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / 'test_metrics.json'
    pred_path = run_dir / 'test_predictions.csv'
    done_path = run_dir / 'COMPLETED.json'
    if done_path.exists() and (not CONFIG['rerun_completed']):
        done = json.loads(done_path.read_text(encoding='utf-8'))
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        predictions = pd.read_csv(pred_path)
        if done['run_id'] != run_id or metrics['run_id'] != run_id or len(predictions) != len(splits['test']) or (predictions.sample_id.tolist() != splits['test'].sample_id.tolist()) or (done['predictions_sha256'] != hashlib.sha256(pred_path.read_bytes()).hexdigest()) or (done.get('metrics_sha256') != hashlib.sha256(metrics_path.read_bytes()).hexdigest()):
            raise RuntimeError(f'Completed-run artifacts are inconsistent: {run_dir}')
        print(f'Verified completed run; skipped training: {run_dir}')
        stale_resume = run_dir / 'last_resume.pt'
        if stale_resume.exists():
            stale_resume.unlink()
        return metrics
    if done_path.exists():
        done_path.unlink()
    atomic_json(run_dir / 'config.json', run_config)
    for name, frame in splits.items():
        atomic_csv(run_dir / f'split_{name}.csv', frame)
    atomic_csv(run_dir / 'train_after_augmentation.csv', train)
    atomic_csv(run_dir / 'conflicting_source_titles.csv', conflicts)
    atomic_json(run_dir / 'data_manifest.json', {**pool_info, 'split_sha256': split_hash, 'counts_before_augmentation': {k: len(v) for k, v in splits.items()}, 'train_after_augmentation': len(train), 'train_sha256': train_hash})
    print(f'\nRun: {EXPERIMENT}, seed={seed}, output={run_dir}')
    print(f'Raw train/val/test: {[len(v) for v in splits.values()]}; train used={len(train)}')
    if len(conflicts):
        print('WARNING: conflicting source titles were handled by the logged legacy keep-first policy.')
    environment_path = run_dir / 'environment.json'
    if environment_path.exists():
        atomic_json(run_dir / f'environment_invocation_{time.time_ns()}.json', software_environment())
    else:
        atomic_json(environment_path, software_environment())
    model, tokenizer, model_meta = make_model_and_tokenizer(device)
    atomic_json(run_dir / 'model_metadata.json', model_meta)
    tokenizer.save_pretrained(run_dir / 'tokenizer')
    train_set = EncodedTitleDataset(train, tokenizer, CONFIG['max_length'], fake_index)
    val_set = EncodedTitleDataset(splits['validation'], tokenizer, CONFIG['max_length'], fake_index)
    test_set = EncodedTitleDataset(splits['test'], tokenizer, CONFIG['max_length'], fake_index)
    generator = torch.Generator().manual_seed(seed)
    loader_kwargs = {'batch_size': CONFIG['batch_size'], 'num_workers': 0, 'pin_memory': True}
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'], eps=1e-08, betas=(0.9, 0.999))
    steps = len(train_loader) * CONFIG['epochs']
    schedule = get_linear_schedule_with_warmup if CONFIG['schedule'] == 'linear' else get_cosine_schedule_with_warmup
    scheduler = schedule(optimizer, num_warmup_steps=int(0.1 * steps), num_training_steps=steps)
    amp = CONFIG['amp']
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best_value = float('inf') if CONFIG['selection'] == 'mean_batch_validation_loss' else -float('inf')
    best_state = None
    best_epoch = None
    history = []
    start_epoch = 0
    last_path = run_dir / 'last_resume.pt'
    if CONFIG['resume'] and last_path.exists() and (not CONFIG['rerun_completed']):
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        if state['run_id'] != run_id:
            raise RuntimeError('Resume config mismatch.')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start_epoch = state['epoch'] + 1
        best_value = state['best_value']
        best_state = state['best_state']
        best_epoch = state['best_epoch']
        history = state['history']
        restore_rng(state['rng'], generator)
        del state
        print(f'Resumed after completed epoch {start_epoch}.')
    for epoch in range(start_epoch, CONFIG['epochs']):
        model.train()
        torch.cuda.synchronize()
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        total_loss = 0.0
        total_samples = 0
        skipped_steps = 0
        optimizer_updates = 0
        for raw in tqdm(train_loader, desc=f'{EXPERIMENT} seed{seed} ep{epoch + 1}', leave=False):
            batch = move_batch(raw, device)
            y = batch['labels']
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp):
                logits, features = forward_batch(model, batch)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; stopped.')
            scaler.scale(loss).backward()
            if CONFIG['clip_norm'] is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['clip_norm'], error_if_nonfinite=True)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                optimizer_updates += 1
            else:
                skipped_steps += 1
            total_loss += loss.item() * len(y)
            total_samples += len(y)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - epoch_start
        val_metrics, _, _, _ = evaluate_model(model, val_loader, criterion, device, amp, fake_index)
        value = val_metrics['mean_batch_loss'] if CONFIG['selection'] == 'mean_batch_validation_loss' else val_metrics['weighted_f1']
        improved = value < best_value if CONFIG['selection'] == 'mean_batch_validation_loss' else value > best_value
        if improved:
            best_value = value
            best_epoch = epoch + 1
            best_state = cpu_model_state(model)
        row = {'epoch': epoch + 1, 'train_loss_sample_mean': total_loss / total_samples, 'train_seconds': training_seconds, 'val_loss_batch_mean': val_metrics['mean_batch_loss'], 'val_accuracy': val_metrics['accuracy'], 'val_macro_f1': val_metrics['macro_f1'], 'val_weighted_f1': val_metrics['weighted_f1'], 'val_auc_fake': val_metrics['auc_fake_positive'], 'selected_checkpoint': bool(improved), 'best_epoch': best_epoch, 'amp_skipped_steps': skipped_steps, 'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024 ** 3, 'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 1024 ** 3, 'optimizer_updates': optimizer_updates, 'training_samples_seen': total_samples, 'training_batches': len(train_loader)}
        history.append(row)
        if CONFIG['save_resume']:
            atomic_torch(last_path, {'run_id': run_id, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'best_value': best_value, 'best_epoch': best_epoch, 'best_state': best_state, 'history': history, 'rng': capture_rng(generator)})
        atomic_csv(run_dir / 'training_log.csv', pd.DataFrame(history))
        print(f"epoch {epoch + 1}: val loss={row['val_loss_batch_mean']:.6f}, macro-F1={row['val_macro_f1']:.6f}, weighted-F1={row['val_weighted_f1']:.6f}, best={best_epoch}")
    if best_state is None:
        raise RuntimeError('No finite best validation checkpoint selected.')
    model.load_state_dict(best_state, strict=True)
    if CONFIG['keep_best_weights']:
        atomic_torch(run_dir / 'best_model.pt', {'model': best_state, 'config': run_config, 'model_metadata': model_meta, 'best_epoch': best_epoch})
    scores, truth, pred, probs = evaluate_model(model, test_loader, criterion, device, amp, fake_index)
    predictions = splits['test'][['sample_id', 'title', 'canonical_label']].copy()
    predictions['true_label'] = truth
    predictions['predicted_label'] = pred
    predictions['true_class'] = np.where(truth == fake_index, 'Fake', 'Real')
    predictions['predicted_class'] = np.where(pred == fake_index, 'Fake', 'Real')
    predictions['prob_fake'] = probs[:, fake_index]
    predictions['prob_real'] = probs[:, 1 - fake_index]
    predictions['seed'] = seed
    predictions['run_id'] = run_id
    atomic_csv(pred_path, predictions)
    scores.update({'experiment': EXPERIMENT, 'variant': VARIANT, 'seed': seed, 'run_id': run_id, 'best_epoch': best_epoch, 'selection': CONFIG['selection'], 'split_sha256': split_hash, 'pool_sha256': pool_info['pool_sha256'], 'train_after_augmentation_sha256': train_hash, 'protocol_kind': CONFIG['kind'], 'fake_label': fake_index, 'parameters': model_meta['total_parameters'], 'output_directory': str(run_dir)})
    atomic_json(metrics_path, scores)
    print('\nFINAL HELD-OUT TEST (unrounded values saved):')
    print(classification_report(truth, pred, labels=[0, 1], target_names=['Fake', 'Real'] if fake_index == 0 else ['Real', 'Fake'], digits=6, zero_division=0))
    print(f"Acc={scores['accuracy']:.6f}; macro-F1={scores['macro_f1']:.6f}; weighted-F1={scores['weighted_f1']:.6f}; AUC(Fake+)={scores['auc_fake_positive']:.6f}")
    atomic_json(done_path, {'run_id': run_id, 'predictions_sha256': hashlib.sha256(pred_path.read_bytes()).hexdigest(), 'metrics_sha256': hashlib.sha256(metrics_path.read_bytes()).hexdigest(), 'test_n': len(predictions), 'best_epoch': best_epoch})
    if last_path.exists():
        last_path.unlink()
    return scores

def run_experiment():
    if CONFIG['selection'] not in ('mean_batch_validation_loss', 'validation_weighted_f1'):
        raise ValueError('Unknown checkpoint-selection rule.')
    if CONFIG['schedule'] not in ('linear', 'cosine'):
        raise ValueError('Unknown learning-rate schedule.')
    if CONFIG['epochs'] < 1 or len(CONFIG['seeds']) != len(set(CONFIG['seeds'])):
        raise ValueError('Require positive epochs and unique seeds.')
    if not torch.cuda.is_available():
        raise RuntimeError('Enable Kaggle GPU T4. This script does not silently switch to CPU.')
    real = resolve_csv(REAL_CSV, 'politifact_real.csv')
    fake = resolve_csv(FAKE_CSV, 'politifact_fake.csv')
    pool, conflicts, info = prepare_title_pool(real, fake, EXPECTED_COUNTS)
    parent = Path(OUTPUT_ROOT) / EXPERIMENT
    parent.mkdir(parents=True, exist_ok=True)
    atomic_json(parent / 'input_files.json', {'real': str(real), 'fake': str(fake), 'pool': info})
    results = []
    with open(parent / 'console.log', 'a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print('\nEXPERIMENT', EXPERIMENT, '\nCONFIG', json.dumps(CONFIG, ensure_ascii=False))
            for seed in CONFIG['seeds']:
                try:
                    results.append(run_one_seed(pool, conflicts, info, int(seed)))
                except Exception:
                    traceback.print_exc()
                    print('Stopped. Fix the error and rerun this same cell to resume from its last completed epoch.')
                    raise
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
                flat = [{k: r[k] for k in ['experiment', 'seed', 'accuracy', 'macro_f1', 'weighted_f1', 'auc_fake_positive', 'ap_fake_positive', 'n', 'best_epoch', 'run_id', 'output_directory']} for r in results]
                atomic_csv(parent / 'seed_results.csv', pd.DataFrame(flat))
            summary = {'experiment': EXPERIMENT, 'n_seeds': len(results), 'seeds': CONFIG['seeds'], 'kind': CONFIG['kind'], 'sd_definition': 'population SD, ddof=0', 'scope': 'Plain BERT6 supplementary experiment: five seeds, ordinary cross entropy, no augmentation.'}
            for key in ['accuracy', 'macro_f1', 'weighted_f1', 'auc_fake_positive', 'ap_fake_positive']:
                values = np.array([r[key] for r in results], dtype=float)
                summary[key] = {'mean': float(values.mean()), 'std_population': float(values.std(ddof=0)), 'std_sample': float(values.std(ddof=1)) if len(values) > 1 else None}
            atomic_json(parent / 'summary.json', summary)
            print('\nSUMMARY\n', json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"Outputs saved to {parent}")

def forward_batch(model, batch):
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    return model(**inputs).logits, None


def make_model_and_tokenizer(device):
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=WEIGHTS_REVISION)
    config = BertConfig.from_pretrained(CHECKPOINT, revision=WEIGHTS_REVISION)
    config.num_hidden_layers = 6
    config.num_labels = 2
    config.id2label = {0: "Fake", 1: "Real"}
    config.label2id = {"Fake": 0, "Real": 1}
    config.problem_type = "single_label_classification"
    config._attn_implementation = "eager"
    model, loading_info = BertForSequenceClassification.from_pretrained(
        CHECKPOINT, revision=WEIGHTS_REVISION, config=config,
        use_safetensors=True, output_loading_info=True)
    missing = loading_info.get("missing_keys", [])
    missing_backbone = [key for key in missing
                        if key not in ("classifier.weight", "classifier.bias")]
    if missing_backbone or loading_info.get("mismatched_keys") or loading_info.get("error_msgs"):
        raise RuntimeError(f"Incomplete pretrained BERT6 load: {loading_info}")
    lower_prefixes = tuple(f"bert.encoder.layer.{index}." for index in range(6))
    allowed_old_buffers = {"bert.embeddings.position_ids", "bert.embeddings.token_type_ids"}
    unexpected_backbone = [key for key in loading_info.get("unexpected_keys", [])
        if key not in allowed_old_buffers and
        (key.startswith(("bert.embeddings.", "bert.pooler.")) or key.startswith(lower_prefixes))]
    if unexpected_backbone:
        raise RuntimeError(f"Unexpected lower-backbone parameters: {unexpected_backbone}")
    if len(model.bert.encoder.layer) != 6 or model.config.num_hidden_layers != 6:
        raise AssertionError("The model must contain exactly six BERT encoder layers.")
    if not all(parameter.requires_grad for parameter in model.bert.parameters()):
        raise AssertionError("The retained BERT embeddings, encoder layers and pooler must be trainable.")
    if not isinstance(model.classifier, nn.Linear) or model.classifier.out_features != 2:
        raise AssertionError("The only classification head must be the standard two-class Linear layer.")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 66956546:
        raise AssertionError(f"Unexpected plain BERT6 parameter count: {parameters}")
    head_hash = hashlib.sha256()
    for name, parameter in model.classifier.named_parameters():
        head_hash.update(name.encode("utf-8"))
        head_hash.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    tokenizer.padding_side = "right"
    meta = {"model_class": type(model).__name__, "checkpoint": CHECKPOINT,
            "weights_revision": WEIGHTS_REVISION, "weights_format": "safetensors",
            "encoder_layers": 6, "hidden_size": model.config.hidden_size,
            "pooler": "standard pretrained BERT CLS pooler (Linear+tanh)",
            "classifier": "standard BERT dropout + Linear(768,2)",
            "loading_info": loading_info, "total_parameters": parameters,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "initial_classifier_sha256": head_hash.hexdigest(),
            "tokenizer": tokenizer.name_or_path, "hf_commit": model.config._commit_hash}
    print(f"Plain BERT6: {len(model.bert.encoder.layer)} pretrained layers; {parameters:,} parameters; standard Linear head.")
    print("Training data: no augmentation; loss: ordinary CrossEntropyLoss.")
    return model.to(device), tokenizer, meta


if __name__ == "__main__":
    run_experiment()
