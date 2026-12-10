# Main experiments

Prepare the data and Linux CUDA environment using the [repository README](../../README.md), then run these commands from the repository root.

| Script | Protocol |
| --- | --- |
| [bermamba_politifact_offline.py](bermamba_politifact_offline.py) | Current PolitiFact BerMamba main classification cohort, file-backed masks, five seeds, validation F1 averaged by class support |
| [deberta_politifact.py](deberta_politifact.py) | DeBERTa-V3-base on the same PolitiFact title pool and five stratified splits, validation macro-F1 |
| [bermamba_politifact_file_mask_control.py](bermamba_politifact_file_mask_control.py) | File-backed arm of the supplementary mask-source comparison, using the notebook Cell 20 trainer |
| [bermamba_politifact_prng.py](bermamba_politifact_prng.py) | PyTorch-dropout arm of the same comparison, using the notebook Cell 21 trainer |
| [bermamba_gossipcop_offline.py](bermamba_gossipcop_offline.py) | Historical GossipCop BerMamba protocol, additionally cleaned title pool |
| [deberta_gossipcop.py](deberta_gossipcop.py) | Historical GossipCop DeBERTa-V3-base protocol, split seed 42 |

### Current PolitiFact main classification

The five seeds run in this order: 4, 42, 999, 1314, 2024. After exact-title deduplication the split sizes are 786/98/99 before augmentation. BerMamba augments Fake training titles and applies class-weighted label-smoothed cross-entropy, supervised contrastive learning, and adversarial weight perturbation. DeBERTa-V3 uses the class frequencies of its unaugmented training partition and follows its own optimizer settings. Both scripts report accuracy, macro-precision, macro-recall, macro-F1, and Real-positive AUC from the held-out split. Across-seed summaries use population standard deviation.

```bash
python experiments/main/bermamba_politifact_offline.py
python experiments/main/deberta_politifact.py
```

BerMamba resets the file offset at the start of the cohort and then advances it across seeds. The script prints split identifiers, checkpoint-selection scores, and mask offsets. It evaluates a separate diagnostic on paired title rewrites after clean test evaluation. Optional rewrite-training and cue-bias settings are present in the source with both switches disabled for the reported model. The diagnostic keeps the selected model fixed and makes no training updates.

### Supplementary mask-source comparison

```bash
python experiments/main/bermamba_politifact_file_mask_control.py
python experiments/main/bermamba_politifact_prng.py
```

Both use the original notebook trainers and seed order 42, 2024, 1314, 999, 4. The file-backed arm advances its buffer across trials in that order. Its outputs are stored separately from the current main cohort.

### Data and checkpoints

| Environment variable | Default | Purpose |
| --- | --- | --- |
| BERMAMBA_DATA_DIR | data/ | Parent of the prepared politifact/ and gossipcop/ CSV directories |
| BERMAMBA_ENTROPY_FILE | data/offline_entropy.bin | Offline mask source, with its default location following BERMAMBA_DATA_DIR |
| BERMAMBA_OUTPUT_DIR | outputs/ | Parent of each local BerMamba output directory |
| BERMAMBA_SAVE_CHECKPOINTS | 1 | Set to 0 to skip writing the current main BerMamba model state dictionaries |
| BERMAMBA_BERT_MODEL | bert-base-uncased | Tokenizer and safetensors checkpoint for the pretrained BERT prefix |
| BERMAMBA_DEBERTA_MODEL | microsoft/deberta-v3-base | DeBERTa tokenizer and pretrained checkpoint |

The file-backed entry points require a readable mask file. The main script writes seed_results.csv and summary.csv under outputs/bermamba_politifact_offline/. Its checkpoint files use best_model_politifact_seed_<seed>.pth and contain model state dictionaries for the [interpretability scripts](../explain). Runs of the mask comparison write to their own script-named directories. DeBERTa keeps each best state in memory and reports scores in the console.

The DeBERTa tokenizer uses sentencepiece and protobuf. Transformers 4.53.3 requires PyTorch 2.6 or newer to load the official DeBERTa .bin checkpoint with its safe weight-loading path. To use an older PyTorch build, set BERMAMBA_DEBERTA_MODEL to a trusted local safetensors checkpoint directory with the corresponding configuration and tokenizer files. [Microsoft DeBERTa-V3-base checkpoint files](https://huggingface.co/microsoft/deberta-v3-base/tree/main)

The GossipCop scripts retain their dataset-specific protocols. The BerMamba notebook log ends during its fifth GossipCop seed. The ISOT archive contains data; its training scripts and checkpoints were unavailable in the source notebook.
