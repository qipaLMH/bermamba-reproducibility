# Kaggle experiments

Paste the selected script into a Kaggle GPU notebook cell. Use the archives in the [repository setup](../../README.md) to prepare the CSVs and entropy buffer. Mount the files at the input paths listed near the top of the script.

| Script | Experiments |
| --- | --- |
| [`bermamba_five_seed_rerun_all.py`](bermamba_five_seed_rerun_all.py) | Five PolitiFact main checkpoints, mask source, bridge width, Mamba-1 and Mamba-2, depth controls, and the optional GossipCop run. Select stages with `RUN_GROUPS`. |
| [`table10_transformer_latency_kaggle.py`](table10_transformer_latency_kaggle.py) | PolitiFact Table 10 Panel A training and single-title latency for the randomly initialized Transformer tails. The default runs 6+6. Set `KEEP_BERT_LAYERS = (4, 6, 8)` to benchmark all three configurations in one GPU session. |

Install the compatible CUDA packages from the repository setup before running the five-seed suite. Run `main_weights` before controls that use those checkpoints. Required paths for the PolitiFact suite are `/kaggle/input/politifact/politifact_real.csv`, `/kaggle/input/politifact/politifact_fake.csv`, and `/kaggle/input/quantum/offline_entropy.bin`. Mount the GossipCop files at `/kaggle/input/realgossipcop/gossipcop_real.csv` and `/kaggle/input/fakegossipcop/gossipcop_fake.csv` if running `gossipcop`. Remove `gossipcop` from `RUN_GROUPS` for a PolitiFact-only session.

The Transformer latency script requires only the PolitiFact CSVs, a CUDA-enabled PyTorch environment, and the dependencies in `requirements.txt`. Its output includes per-seed results and summary CSVs under `/kaggle/working/table10_transformer_latency`.
