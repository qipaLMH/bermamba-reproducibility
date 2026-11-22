# BerMamba reproducibility

BerMamba is a headline classifier that combines the first six BERT layers with bidirectional Mamba blocks and a multi-prototype RBF-KAN classification head. This repository contains training, ablation, and interpretability scripts recovered from the experiment notebook and the revision runs.

## Experiment scripts

| Directory | Contents |
| --- | --- |
| [`experiments/main`](experiments/main) | Core BerMamba training and evaluation, with dataset and mask-source settings documented alongside the scripts |
| [`experiments/ablation`](experiments/ablation) | Component and architecture controls, with the settings for each experiment |
| [`experiments/explain`](experiments/explain) | Representation probes and model diagnostics, including instructions for analyses that need trained weights |

Use the commands in each experiment directory's README. Run each experiment with its own documented data split, training recipe, and seeds when comparing runs.

## Data and offline entropy

Download the five attachments from [Research assets v1](https://github.com/qipa24/bermamba-reproducibility/releases/tag/research-assets-v1). GitHub CLI users can download them from the root of a cloned repository.

```bash
gh release download research-assets-v1 --dir downloads
python tools/prepare_data.py downloads --with-entropy
```

The preparation script checks file sizes and SHA-256 digests against [`docs/materials.json`](docs/materials.json), then writes the CSVs under `data/politifact`, `data/gossipcop`, and `data/isot`. `--with-entropy` also places the 500 MiB `offline_entropy.bin` under `data/` for the file-backed training-mask source. Omit that flag for experiments that use only the CSVs.

PolitiFact and GossipCop metadata come from [FakeNewsNet](https://github.com/KaiDMML/FakeNewsNet). The ISOT archive contains the Fake and True CSVs from the [University of Victoria ISOT research lab](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/). Refer to the original sources for attribution and terms of use.

## Runtime

Use Linux with a CUDA GPU and Python 3.11. Install a CUDA-enabled PyTorch build and the matched `causal-conv1d` and `mamba-ssm` builds for its CUDA version, Python version, and C++ ABI. Then install the Python dependencies.

```bash
python -m pip install -r requirements.txt
python -c 'import torch; from mamba_ssm import Mamba; print(torch.__version__, torch.cuda.is_available())'
```

The saved Kaggle environment used a Tesla T4, PyTorch 2.4.0 with CUDA 12.1, `causal-conv1d` 1.4.0, `mamba-ssm` 2.2.4, and Transformers 4.53.3. See the [PyTorch setup instructions](https://pytorch.org/get-started/locally/) and [Mamba installation instructions](https://github.com/state-spaces/mamba#installation) for a compatible runtime. Pretrained encoders and tokenizers are resolved by the scripts on first use. Keep locally trained checkpoints and outputs outside Git.
