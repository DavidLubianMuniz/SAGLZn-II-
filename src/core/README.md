# `src/core/`

Nucleo agnostico al modelo. Aqui vive lo necesario para entrenar, evaluar y
orquestar modelos MIL sin que los entrypoints conozcan los detalles internos de
cada arquitectura.

## Estructura

- [`utils/`](utils/README.md): `Trainer`, `LightningModule` generico y bloques
  de red compartidos.
- [`experiments/`](experiments/): sistema declarativo nuevo para suites,
  sweeps, grids, ablaciones, pooler comparison y multi-seed.
- [`data/`](data/README.md): `Dataset`, `DataModule` y dataclasses de
  configuracion.
- [`models/`](models/README.md): modelos MIL.
- [`poolers/`](poolers/README.md): implementaciones de poolers y factoria
  `build_pooler`.
- `metrics/`: metricas binarias reutilizables y logging de metricas de
  Lightning.
- `evaluation/`: evaluacion post-entrenamiento, incluida evaluacion
  patch -> vertice.
- `regularization/`: regularizadores/losses auxiliares MIL.
- `enums/`: enums compartidos (`Pooler`, `ModelOutput`, etc.).

## Filosofia

- Modelo y pooler se construyen por separado.
- `model_config` es un `dict` reenviado al `__init__` del modelo.
- La experimentacion nueva se define en YAML/JSON/TOML/Python y se lanza con
  `scripts/Train/experiment.py`.
- Los flujos Optuna/gridSensitivity antiguos se han retirado del codigo activo.
