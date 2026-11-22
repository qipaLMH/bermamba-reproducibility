"""Five-seed pretrained BERT6 with a randomly initialized Transformer tail from revision experiment 04."""


VARIANT = 'bert6_transformer6'
EXPERIMENT = '04_bert6_transformer6_control'
EXPECTED_COUNTS = (983, 557, 426)
CONFIG = {'kind': 'matched',
 'protocol_version': 'matched_bert6_tail_prng_v1',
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
 'augmentation_passes': 4,
 'class_weighting': True,
 'label_smoothing': 0.1,
 'scl_weight': 0.1,
 'awp_start_epoch': 3,
 'save_resume': True,
 'resume': True,
 'rerun_completed': False,
 'keep_best_weights': True}

SHARED_TRAINING_CODE_SHA256 = 'ffd0ce60d9135103840fef16aa00a0e6b82c6854b066e68351eb16034dc0075a'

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
    if not explicit.is_file():
        raise FileNotFoundError(f"Missing {filename}: {explicit}. Run tools/prepare_data.py first.")
    return explicit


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
    # Best weights remain by default, avoiding >20GB of optimizer files over seeds.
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
                    print("Stopped. Fix the error and rerun this same cell to resume from its last completed epoch.")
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
            print(f"Outputs saved to {parent}")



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
