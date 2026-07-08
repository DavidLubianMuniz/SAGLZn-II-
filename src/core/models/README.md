# Modelos

Modelos MIL y variantes usadas por el pipeline moderno.

## Modelos principales

- `MILInstance.py`
- `MILSInstanceMLP.py`
- `MILSFeatureExpertMLP.py`
- `MILSHybridMLP.py`
- `AbstractFeatureMixer.py` (optional module for `MILSFeatureExpertMLP`)

## AbstractFeatureMixer

`AbstractFeatureMixer` learns K abstract features from the original feature axis
without writing new features to disk. It is currently wired into
`MILSFeatureExpertMLP` through:

- `use_abstract_mixer`
- `n_abstract_features`
- `abstract_mixer_mode`: `replace` or `concat`
- `abstract_mixer_norm`: `softmax`, `entmax15`, or `sparsemax`
- gate, entropy, and diversity regularization parameters

When enabled, the mixer transforms `sample["input_feat"]` before the CNN. In
`replace` mode the effective number of input features is K; in `concat` mode it
is F + K. The model exposes `get_abstract_feature_summary(...)` and training
writes `abstract_features_summary.json` plus `abstract_features_weights.csv`.

## Anadir un modelo nuevo

1. Crear el `.py` en la familia que corresponda.
2. Asegurar que el `__init__` acepta `pooler` y todos los hparams como
   argumentos explicitos.
3. Asegurar que `forward(sample)` devuelve
   `(bag_output, instance_output, bag_embed, patch_embed)`.
4. Registrar el modelo en `core.experiments.training.MODEL_REGISTRY`.
5. Definir sus argumentos en `core.experiments.training.model_config(...)` para
   que lo puedan usar `scripts/Train/train.py` y `scripts/Train/experiment.py`.

No hace falta tocar el `Trainer`, el `LightningModule` ni el `DataModule`.
