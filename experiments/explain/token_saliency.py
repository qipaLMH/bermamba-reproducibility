"""Embedding-gradient saliency from notebook cells 14 and 15 (one-based)."""

import argparse
import csv
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_TITLES = (
    "The Pentagon has NOT confirmed the rumors despite the widespread reports.",
    "Trump says the economy is great, but the actual data contradicts this.",
    "Actually, the new vaccine study is a complete fabrication and false.",
)


def embedding_saliency(model, tokenizer, title, device, torch):
    inputs = tokenizer(
        title,
        return_tensors="pt",
        add_special_tokens=True,
        max_length=128,
        padding="max_length",
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    embedding_weight = model.bert.embeddings.word_embeddings.weight
    embedding_weight.requires_grad_(True)
    output = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = output[0]  # logits are first for both BerMamba and the BERT classifier.
    predicted_class = int(logits[0].argmax().item())
    score = logits[0, predicted_class]
    gradient, = torch.autograd.grad(score, embedding_weight)

    # Match the notebook by scoring each vocabulary row, including padding
    # during normalization. Repeated IDs use the same vocabulary-row gradient.
    norms = gradient[input_ids[0]].norm(dim=1).detach().cpu().numpy()
    normalized = (norms - norms.min()) / (norms.max() - norms.min() + 1e-8)
    valid_length = int(attention_mask.sum().item())
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, :valid_length].tolist())
    return predicted_class, tokens, norms[:valid_length], normalized[:valid_length]


def save_heatmaps(results, label, path, plt):
    max_tokens = max(len(tokens) for _, _, tokens, _, _ in results)
    width = max(8, min(24, max_tokens * 0.55))
    figure, axes = plt.subplots(len(results), 1, figsize=(width, 2.2 * len(results)), squeeze=False)
    for number, (axis, (title, predicted_class, tokens, _, scores)) in enumerate(
        zip(axes[:, 0], results), start=1
    ):
        heatmap = axis.imshow(scores[None, :], cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        axis.set_yticks([])
        axis.set_xticks(range(len(tokens)), tokens, rotation=45 if max_tokens > 18 else 0)
        axis.tick_params(axis="x", length=0, labelsize=8 if max_tokens > 60 else 9)
        subtitle = title if len(title) <= 115 else title[:112] + "..."
        axis.set_title(f"{label} · case {number} · class {predicted_class}\n{subtitle}", fontsize=10)
        figure.colorbar(heatmap, ax=axis, pad=0.02, label="Normalized gradient norm")
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Override the trained PolitiFact BerMamba state dictionary.")
    parser.add_argument("--bert-checkpoint", type=Path, help="Optionally compare with a trained BERT classifier state dictionary.")
    parser.add_argument("--text", action="append", help="Title to analyze. Repeat for additional titles.")
    args = parser.parse_args()
    output_root = Path(os.environ.get("BERMAMBA_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
    checkpoint_dir = Path(os.environ.get("BERMAMBA_CHECKPOINT_DIR", output_root / "bermamba_politifact_offline"))
    seed = int(os.environ.get("BERMAMBA_SEED", "2024"))
    checkpoint = args.checkpoint or checkpoint_dir / f"best_model_politifact_seed_{seed}.pth"
    if not checkpoint.is_file():
        parser.error(f"BerMamba checkpoint not found at {checkpoint}. Train the PolitiFact model or pass --checkpoint.")
    if args.bert_checkpoint is not None and not args.bert_checkpoint.is_file():
        parser.error(f"BERT checkpoint not found at {args.bert_checkpoint}.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from transformers import BertForSequenceClassification, BertTokenizer

    if not torch.cuda.is_available():
        parser.error("BerMamba saliency requires a CUDA-enabled PyTorch and Mamba runtime.")

    sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "main"))
    from bermamba_politifact_offline import BERT_MODEL, BERT_MAMBA_ADV

    device = torch.device("cuda")
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
    titles = args.text or DEMO_TITLES
    candidates = [("BerMamba", "bermamba", checkpoint, BERT_MAMBA_ADV)]
    if args.bert_checkpoint is not None:
        candidates.append((
            "Fine-tuned BERT",
            "bert",
            args.bert_checkpoint,
            lambda: BertForSequenceClassification.from_pretrained(BERT_MODEL, num_labels=2, use_safetensors=True),
        ))

    output_dir = output_root / "explain" / "token_saliency"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, model_slug, model_path, build_model in candidates:
        model = build_model()
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        model.to(device).eval()
        results = [(title, *embedding_saliency(model, tokenizer, title, device, torch)) for title in titles]
        del model

        for case, (title, predicted_class, tokens, norms, scores) in enumerate(results, start=1):
            for position, (token, norm, score) in enumerate(zip(tokens, norms, scores)):
                rows.append((label, case, title, predicted_class, position, token, float(norm), float(score)))
        save_heatmaps(results, label, output_dir / f"{model_slug}_saliency.png", plt)

    with (output_dir / "token_saliency.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("model", "case", "title", "predicted_class", "position", "token", "gradient_l2", "normalized_saliency"))
        writer.writerows(rows)
    print(f"Saved saliency results to {output_dir}")


if __name__ == "__main__":
    main()
