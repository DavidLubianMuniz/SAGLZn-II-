# Codigo fuente (`src/`)

`src/` contiene todo el codigo importable del proyecto. Esta pensado para
usarse con `PYTHONPATH=src` o con `pip install -e .`.

## Estructura

- [`core/`](core/README.md): nucleo agnostico al dominio. Contiene
  dataclasses de configuracion, `Trainer`, `LightningModule`, modelos MIL,
  poolers, evaluacion y el sistema nuevo de experimentos.
- `masif/`: restos del MaSIF original usados para preprocesado
  (`pdb_extract_and_triangulate`, `compute_input_feat`, etc.).

Los entrypoints activos para entrenamiento/experimentos son:

```text
scripts/Train/train.py
scripts/Train/experiment.py
```

Los flujos Optuna/gridSensitivity antiguos se han retirado para que no se
mezclen con las suites declarativas actuales.

## Convencion de imports

Todo el codigo del proyecto se importa con la raiz `core.`:

```python
from core.utils.Trainer import Trainer
from core.poolers.BasePooler import BasePooler
```

Cualquier import `modern_masif.src.core...` debe considerarse legado y
corregirse.
