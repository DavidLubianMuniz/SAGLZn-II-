# `src/core/data/`

Carga de datos y dataclasses de configuración.

## Contenido

- `Dataset.py`              — `Dataset` base con caché LRU por proceso, abstracto. Las subclases (en `src/masif_site/`) implementan `_get_length`, `_get_item_uncached` y `get_item_size`.
- `DataModule.py`           — `DataModule` (Lightning) que monta el `DatasetSite` para train y val, gestiona `DistributedSampler` automáticamente cuando hay multi-GPU y aplica el `collate_fn` proporcionado por el `Trainer`.
- `dataclasses/`            — dataclasses con la configuración estática de cada subsistema.

## `dataclasses/`

Cada `dataclass` agrupa la configuración de uno de los subsistemas. Son simples contenedores tipados, sin lógica.

- `DataConfig`         — rutas a `train.txt` / `val.txt`, raíz de los datos preprocesados, `protein_batch_size`, `threshold`, `num_workers`.
- `TrainerConfig`      — `strategy`, `max_epochs`, `device`, `devices`, `gpu_id`, `matmul_precision`, `patience`, `continue_dir`.
- `OptimizationConfig` — `lr`, `loss_fn` (string o `nn.Module`), `model_output_type` (`ModelOutput`), `weight_decay`, `regularization`, focales (`focal_alpha`, `focal_gamma`), losses auxiliares (`use_contrastive_loss`, `use_patch_smooth_loss`, `use_attention_entropy_loss` y sus `lambda_*`), constantes numéricas (`smooth_eps`, `contrast_temp`, `patch_smooth_use_dist`).
- `PoolerConfig`       — `pooling_type: Pooler`, `eps: float`, `kwargs: dict[str, Any]`. Los `kwargs` se reenvían tal cual al `__init__` del pooler que selecciona la factoría `build_pooler`.

## Convenciones

- **Sin valores derivados.** Si un campo se puede calcular a partir de otro (p. ej. el nombre normalizado de la loss), se calcula al construir el `LightningModule`, no se guarda en el dataclass.
- **Sin valores por defecto "mágicos".** Los campos con default en `OptimizationConfig` son los que de verdad rara vez se cambian; el resto se exigen al construir.
- **`PoolerConfig.kwargs` no se valida.** Los `kwargs` se entregan al pooler con `**kwargs`. Una clave desconocida hace que peta el `__init__`, que es exactamente lo que queremos.
