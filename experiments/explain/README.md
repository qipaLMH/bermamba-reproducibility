# Interpretability experiments

| Script | Notebook cell | Outputs |
| --- | --- | --- |
| [`bert_layer_probes.py`](bert_layer_probes.py) | 11 | PolitiFact linear-probe accuracy by BERT layer, as a CSV and a plot |
| [`token_saliency.py`](token_saliency.py) | 14, 15 | Embedding-gradient norms by title token, as a CSV and heatmaps |
| [`entity_counterfactual.py`](entity_counterfactual.py) | 35 | Metrics and case-level predictions after masking or replacing a single dictionary-matched entity with a same-type entity |
| [`bridge_representation_probe.py`](bridge_representation_probe.py) | 36 | Linear probe scores and mutual-information estimates for representations before and after the first bridge |
| [`error_analysis.py`](error_analysis.py) | 39 | Confusion matrix, case-level predictions, and error categories |

Prepare the PolitiFact data using [the project setup](../../README.md), then run the scripts from the repository root.

```bash
python experiments/explain/bert_layer_probes.py
python experiments/explain/token_saliency.py
python experiments/explain/entity_counterfactual.py
python experiments/explain/bridge_representation_probe.py
python experiments/explain/error_analysis.py
```

The BERT layer probe uses the pretrained BERT encoder directly. The other scripts use a trained PolitiFact BerMamba state dictionary and default to seed `2024`. Run [`bermamba_politifact_offline.py`](../main/bermamba_politifact_offline.py) to produce a compatible checkpoint under `outputs/bermamba_politifact_offline/`. If you already have a checkpoint from the same model and split, set `BERMAMBA_CHECKPOINT_DIR` to its containing directory. Set `BERMAMBA_SEED` to select its seed. The expected filename is `best_model_politifact_seed_<seed>.pth`.

The analyses use the supplied model in evaluation mode. To replicate a historical single-checkpoint diagnostic, supply the checkpoint for that run. Retrained checkpoints provide compatible inputs for the same diagnostic scripts. Outputs default to `outputs/explain/` and include the individual experiment's tables and intermediate arrays where applicable. Entity-based analyses use the dictionaries recorded in their source cells. The [bridge-width control](../ablation/bridge_width_control.py) provides the associated architecture comparison.

The saliency script uses the three example titles from the notebook by default. Supply `--text "Your title"` to choose a title and repeat the flag for additional cases. The script uses the norm of the predicted logit's gradient with respect to each token's word-embedding row. Repeated occurrences of the same token ID share the row's gradient. Scores are normalized within each title, with padding included in normalization and omitted from the displayed tokens.

The optional `--bert-checkpoint /path/to/bert_baseline_politifact.pth` argument adds the fine-tuned BERT comparison. Use a locally trained state dictionary or the original checkpoint if available. The repository supplies the code to compute and plot saliency from the specified weights.

## Routing analysis

Run `python experiments/explain/routing_macro_f1.py` to reproduce the PolitiFact routing figure. The script reconstructs the confusion matrices from aggregate class statistics for the five main BerMamba runs and plots the expected M-F1 from uniform routing and the theoretical ceiling under a perfect verifier. The output is `outputs/explain/routing_macro_f1/fig9_routing_politifact.pdf`.
