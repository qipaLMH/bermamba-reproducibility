# Main experiments

Run these commands from the repository root after preparing the data and setting up the Linux CUDA environment in the [repository README](../../README.md).

| Script | Notebook cell | Protocol |
| --- | --- | --- |
| `bermamba_politifact_offline.py` | 20 | BerMamba on PolitiFact with file-backed dropout masks, five seeds, and validation weighted-F1 selection. |
| `bermamba_politifact_prng.py` | 21 | PolitiFact counterpart using PyTorch dropout, with five seeds and validation weighted-F1 selection. |
| `bermamba_gossipcop_offline.py` | 24 | BerMamba on the additionally cleaned GossipCop title pool, with five seeds and validation macro-F1 selection. |
| `deberta_politifact.py` | 28 | DeBERTa-V3-base on PolitiFact, with five seeds and validation macro-F1 selection. |
| `deberta_gossipcop.py` | 30 | DeBERTa-V3-base on GossipCop, with split seed 42 and validation weighted-F1 selection. |

Cell numbers are one-based positions in the original notebook, including Markdown cells.

```bash
python experiments/main/bermamba_politifact_offline.py
python experiments/main/bermamba_politifact_prng.py
python experiments/main/bermamba_gossipcop_offline.py
python experiments/main/deberta_politifact.py
python experiments/main/deberta_gossipcop.py
```

## Data and checkpoints

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `BERMAMBA_DATA_DIR` | `data/` | Parent directory of `politifact/` and `gossipcop/`, each with the prepared real and fake CSVs. |
| `BERMAMBA_ENTROPY_FILE` | `data/offline_entropy.bin` | Byte buffer for the two offline scripts. The default follows `BERMAMBA_DATA_DIR` if set. |
| `BERMAMBA_OUTPUT_DIR` | `outputs/` | Parent of the BerMamba checkpoint directories. |
| `BERMAMBA_BERT_MODEL` | `bert-base-uncased` | BERT tokenizer and safetensors checkpoint used for the pretrained prefix. |
| `BERMAMBA_DEBERTA_MODEL` | `microsoft/deberta-v3-base` | DeBERTa-V3 tokenizer and pretrained checkpoint. |

The default data and output directories are relative to the repository root. The two offline scripts read the entropy file once and consume it in sequence across training seeds. They stop if the file is missing or empty. The PRNG script requires only the CSVs and BERT weights. These settings apply to the Mamba output masks. Data augmentation, model initialization, and other dropout layers retain their original software randomness.

Each BerMamba script saves its best-validation state dictionary in a subdirectory named after the script. For example, the seed-42 PolitiFact offline checkpoint is `outputs/bermamba_politifact_offline/best_model_politifact_seed_42.pth`. Use that file with checkpoint-based interpretation scripts for the corresponding experiment. The DeBERTa scripts keep each best state in memory and report final metrics in the console.

The DeBERTa tokenizer uses `sentencepiece` and `protobuf`. Transformers 4.53.3 requires PyTorch 2.6 or newer to load the official DeBERTa `.bin` checkpoint. If using an older PyTorch build, point `BERMAMBA_DEBERTA_MODEL` to a trusted local safetensors checkpoint directory with the corresponding configuration and tokenizer files. [Microsoft DeBERTa-V3-base checkpoint files](https://huggingface.co/microsoft/deberta-v3-base/tree/main)

## Evaluation and source coverage

PolitiFact removes duplicate titles before the stratified 80/10/10 split. BerMamba augments the training pool with four passes over Fake titles and selects the checkpoint by validation weighted-F1. The final report gives accuracy, macro-F1, weighted-F1, and AUC separately. PolitiFact uses Real as the AUC positive class. GossipCop uses Fake as the AUC positive class. The BerMamba GossipCop run filters and cleans titles before splitting, with two passes of Fake-title augmentation. The DeBERTa GossipCop run uses its own deduplicated pool and reports weighted-F1.

The retained PolitiFact offline notebook run recorded weighted-F1 `0.9049 ± 0.0103`, where the old summary used a combined macro/weighted label. The manuscript's main macro-F1 `0.9056 ± 0.0136` is from a separate reported run. The retained GossipCop BerMamba log ends during the fifth seed. Multi-seed summaries print the mean and population standard deviation.

The ISOT archive is available in the research assets. The notebook retains an ISOT data-summary cell. Its training code and checkpoints were unavailable in the source notebook.
