# Interpretability experiments

| Script | Notebook cell | Outputs |
| --- | --- | --- |
| [`bert_layer_probes.py`](bert_layer_probes.py) | 11 | PolitiFact linear-probe accuracy by BERT layer, as a CSV and a plot |
| [`entity_counterfactual.py`](entity_counterfactual.py) | 35 | Metrics and case-level predictions after masking or replacing a single dictionary-matched entity with a same-type entity |
| [`bridge_representation_probe.py`](bridge_representation_probe.py) | 36 | Linear probe scores and mutual-information estimates for representations before and after the first bridge |
| [`error_analysis.py`](error_analysis.py) | 39 | Confusion matrix, case-level predictions, and error categories |

Prepare the PolitiFact data using [the project setup](../../README.md), then run the scripts from the repository root.

```bash
python experiments/explain/bert_layer_probes.py
python experiments/explain/entity_counterfactual.py
python experiments/explain/bridge_representation_probe.py
python experiments/explain/error_analysis.py
```

The BERT layer probe uses the pretrained BERT encoder directly. The other scripts use a trained PolitiFact BerMamba state dictionary and default to seed `2024`. Run [`bermamba_politifact_offline.py`](../main/bermamba_politifact_offline.py) to produce the matching checkpoint under `outputs/bermamba_politifact_offline/`. If you already have a checkpoint from the same model and split, set `BERMAMBA_CHECKPOINT_DIR` to its containing directory. Set `BERMAMBA_SEED` to select its seed. The expected filename is `best_model_politifact_seed_<seed>.pth`.

The analyses use the supplied model in evaluation mode. Outputs default to `outputs/explain/` and include the individual experiment's tables and intermediate arrays where applicable. Entity-based analyses use the dictionaries recorded in their source cells. The [bridge-width control](../ablation/bridge_width_control.py) provides the associated architecture comparison.
