# `src/core/utils/`

Utilidades compartidas para entrenamiento e inferencia. La carpeta se mantiene
deliberadamente pequena: metricas, evaluacion post-entrenamiento,
regularizaciones y experimentos viven en modulos especificos fuera de `utils/`.

## Contenido

- `Trainer.py`: clase `Trainer` con `train(...)`. Orquesta
  `pooler -> model -> LightningModule -> DataModule -> lightning.Trainer.fit`
  y guarda artefactos.
- `Lightning.py`: `LightningModule` generico (`Lightning`) que envuelve modelos
  con la firma de forward acordada. Expone tambien `BinaryFocalLoss` y
  `build_loss(...)`.
- `Utilities.py`: helpers compartidos para hparams, parseo de strings y
  recomendaciones top-k.
- `BaseTester.py`: clase de test legada.
- `VertexPooler.py`: utilidades historicas especificas para pooling a nivel de
  vertice.
- `Models/`: bloques de red reutilizables: `CNN`, `MLP`, `GNN` y
  `Gaussiankernels`.

La experimentacion nueva vive en `core.experiments` y se lanza desde:

```bash
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml
```

Los flujos Optuna/gridSensitivity antiguos se han retirado para evitar mezclar
resultados legacy con las suites declarativas actuales.
