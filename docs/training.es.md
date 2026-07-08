# Entrenamiento en NNAF

## Punto de entrada

Entrenamiento desde un YAML:

```bash
python scripts/train/train.py --config configs/train/default.yaml
```

Sobrescribir valores desde linea de comandos:

```bash
python scripts/train/train.py --config configs/train/default.yaml --run-id my_experiment --seed 42 --lr 0.0003 --batch-size 32
```

## Configuracion

El YAML de configuracion tiene secciones para datos, modelo, optimizacion y
logging. Ver `configs/train/default.yaml` para el esquema completo.

Secciones principales:
- **Datos**: preprocessed_root, train_list, val_list, test_list, features, patch_label, drop_last
- **Modelo**: arquitectura, parametros CNN, pooler
- **Optimizacion**: learning rate, weight decay, epochs, early stopping
- **Logging**: log_every_n_steps, log_every_n_epochs, checkpoint_metric

El `batch_size` por defecto es `32` proteinas por batch, igual que el valor
documentado en los experimentos de modern_masif. No es el numero de parches:
cada proteina se mantiene como una bolsa MIL independiente y se procesa en GPU
proteina a proteina.

## Funcion de perdida

El objetivo de entrenamiento sigue `modern_masif`: el modelo se entrena con
**Bag BCE**, entropia cruzada binaria sobre predicciones por proteina. El batch
de entrenamiento no contiene ground truth a nivel de parche.

Reglas importantes:
- Los labels de parche nunca se usan para calcular la perdida de entrenamiento.
- Los labels de bolsa se cargan desde la lista de proteinas o desde `metadata.json` / `protein_summary.json`.
- El entrenamiento falla si falta `binary_label` a nivel de proteina; no lo infiere a partir de labels de parche.
- `patch_loss_weight` debe permanecer en `0.0`. Cualquier valor distinto lanza error antes de entrenar.
- Los labels de parche pueden usarse en validacion/test para auditar localizacion, pero no durante la optimizacion.

Esto es importante porque un modelo MIL normalmente debe aprender la evidencia
de instancia a traves del objetivo de bolsa y del pooler. Una perdida oculta a
nivel de parche filtraria ground truth espacial y dejaria de coincidir con el
planteamiento MIL previsto.

## Paridad con modern_masif

La ruta FeatExpert por defecto replica la arquitectura `MILSFeatureExpertMLP`
que funcionaba en `modern_masif`:
- la CNN calcula descriptores gaussianos polares para varias rotaciones y usa max pooling sobre rotaciones;
- los modelos separados devuelven un embedding por caracteristica, con forma `(parche, caracteristica, emb_dim)`;
- FeatExpert aplica un MLP experto por caracteristica y un gate sobre los embeddings concatenados;
- `pooler_mode: direct` aplica top-k/max/mean/LSE directamente sobre logits de instancia;
- `pooler_mode: attention` calcula la atencion desde embeddings y agrega logits de instancia;
- la temperatura es un parametro entrenable y se aplica al logit de bolsa despues del pooling.
- `drop_last` es `false`, asi que no se descartan proteinas silenciosamente al final de una epoca.
- los dataloaders de entrenamiento omiten `patch_labels`; validacion/test los incluyen solo para metricas de parche.

Los nombres principales de metricas tambien coinciden con modern_masif:
`train_loss`, `val_loss`, `train_auroc`, `val_auroc`, `train_accuracy`,
`val_accuracy`, `train_recall`, `val_recall`, `train_precision`,
`val_precision`, `train_f1`, `val_f1`, `train_kappa` y `val_kappa`.
NNAF conserva ademas las metricas explicitas `train/bag_*`, `val/bag_*` y
`val/patch_*` para matrices de confusion y auditoria de localizacion.

## Modelos disponibles

| Modelo | Nombre de registro | Descripcion |
|--------|-------------------|-------------|
| MILInstance | `mil_instance` | CNN unificada + MLP + pooler |
| MILSInstanceMLP | `mils_instance_mlp` | CNN separada (una por feature) |
| MILFeatExpert | `mil_feat_expert` | Expertos por feature + gating + abstract mixer |
| MILDSMIL | `mil_dsmil` | Agregacion por instancia critica |
| MILTransMIL | `mil_transmil` | Transformer ligero para interaccion entre parches |

## Poolers disponibles

| Pooler | Nombre de registro | Descripcion |
|--------|-------------------|-------------|
| Max | `max` | Maximo score por instancia |
| Mean | `mean` | Media de scores |
| TopK | `topk` | Media de top-k scores (fraccion o fijo) |
| Attention | `attention` | Pooling ponderado por atencion aprendida |
| LSE | `lse` | Log-sum-exp |

## Estructura de salida

Cada entrenamiento produce:
```
{output_root}/{run_id}/seed_{seed}/
  config_resolved.yaml
  checkpoints/best.ckpt
  train_metrics.log
  train_progress.log
  logs/metrics.csv
  logs/metrics_long.csv
  train_metrics_latest.json
  val_metrics_latest.json
  test_metrics.json
  test_predictions.pt
  *_confusion_matrices.json
  *_confusion_matrix.csv
```
