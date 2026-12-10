# Ablation and architecture controls

Run these scripts from the repository root after preparing the PolitiFact CSVs. Notebook cell numbers count all cells from one, including Markdown cells.

| Script | Source | Experiment |
| --- | --- | --- |
| [`component_ablation_prng.py`](component_ablation_prng.py) | Cell 6 | Historical full-model reference, bridge removal, bidirectional-to-unidirectional Mamba, KAN replacement by MLP, and AWP removal with software-generated masks |
| [`component_ablation_offline.py`](component_ablation_offline.py) | Cell 7 | Component ablation with file-backed masks |
| [`data_efficiency.py`](data_efficiency.py) | Cell 9 | Train on different fractions of the training pool and test on the fixed split |
| [`bridge_width_control.py`](bridge_width_control.py) | Cell 37 | Compare the 384-wide bottleneck with a 768-wide control using classification, entity replacement, and linear probes |
| [`prototype_sensitivity.py`](prototype_sensitivity.py) | Cell 38 | Prototype counts of 1, 2, 4, 8, and 16, with test metrics and single-sample latency |
| [`bert6_plain.py`](bert6_plain.py) | Revision experiment 03 | Fine-tune the pretrained BERT prefix at six layers with the standard classification head and plain cross-entropy |
| [`bert6_transformer6.py`](bert6_transformer6.py) | Revision experiment 04 | Pretrained six-layer BERT prefix and six randomly initialized Transformer layers under the matched revision recipe |

For example, run `python experiments/ablation/component_ablation_prng.py` to print the component metrics and save the radar plot. Outputs default to `outputs/ablation/`. The scripts share the data layout documented in the [repository setup](../../README.md). Set `BERMAMBA_DATA_DIR` or `BERMAMBA_OUTPUT_DIR` to override the defaults.

The file-backed component and data-efficiency scripts default to `data/offline_entropy.bin`. Their original cells referenced a file named `quantum_data_500mb.bin`. Byte-for-byte equivalence with the original file is unverified. Set `BERMAMBA_ENTROPY_FILE` to use a specific byte buffer.

The bridge-width script requires the trained full BerMamba checkpoints for all five seeds. The [main offline training script](../main/bermamba_politifact_offline.py) produces compatible state dictionaries. For historical weights stored elsewhere, set `BERMAMBA_CHECKPOINT_DIR` to the directory containing `best_model_politifact_seed_<seed>.pth`. The bridge-width script trains the non-bottleneck control using the notebook PRNG recipe when its checkpoints do not exist. The prototype sweep uses the same PRNG trainer.

The bridge-width control uses seeds 42, 4, 1314, 999, and 2024, with main-cohort checkpoints as its bottleneck reference. The Transformer-tail script uses seeds 42, 2024, 1314, 999, and 4 and retains four training-only augmentation passes, weighted and smoothed cross-entropy, supervised contrastive loss, adversarial weight perturbation, and PRNG masks. Plain BERT6 retains its historical five-seed plain cross-entropy protocol with zero augmentation.
