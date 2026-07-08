# Experimentos en NNAF

Este documento describe el sistema de experimentos de NNAF para entrenamientos
organizados. Sigue la misma filosofia practica que el sistema anterior de
`modern_masif`: un fichero YAML define una suite de experimentos, la suite se
expande en trabajos individuales, cada trabajo se repite con varias semillas y
al final se escriben resultados por semilla y resumenes agregados.

## Indice

1. [Objetivo](#objetivo)
2. [Puntos de entrada](#puntos-de-entrada)
3. [Estructura de directorios](#estructura-de-directorios)
4. [Estructura YAML](#estructura-yaml)
5. [Tipos de experimento](#tipos-de-experimento)
6. [Barridos sobre origen de datos](#barridos-sobre-origen-de-datos)
7. [Ejecucion paralela sensible a recursos](#ejecucion-paralela-sensible-a-recursos)
8. [Metricas de entrenamiento](#metricas-de-entrenamiento)
9. [Matrices de confusion](#matrices-de-confusion)
10. [Archivos generados](#archivos-generados)
11. [Como interpretar los resultados](#como-interpretar-los-resultados)
12. [Flujo de trabajo recomendado](#flujo-de-trabajo-recomendado)

---

## Objetivo

La capa de experimentos sirve para comparar modelos, estrategias de pooling,
caracteristicas, hiperparametros y origenes de datos sin lanzar cada
entrenamiento manualmente. Una suite define:

- la configuracion base de entrenamiento;
- los parametros que se van a variar;
- las semillas aleatorias;
- la politica de ejecucion en GPU/subprocesos;
- el directorio donde se guardan los resultados.

La capa de experimentos no reconstruye el preprocesado. Asume que ya existen
`preprocessed_root`, `train_list`, `val_list` y `test_list`.

---

## Puntos de entrada

Entrenamiento individual:

```bash
python scripts/train/train.py --config configs/train/default.yaml
```

Suite de experimentos:

```bash
python scripts/experiments/experiment.py --config configs/experiments/baselines/attention.yaml
```

Varias suites en cola:

```bash
python scripts/experiments/experiment.py --configs configs/experiments/sweeps/topk_sweep.yaml configs/experiments/ablations/feature_leave_one_out.yaml
```

Ejecucion de prueba sin entrenar:

```bash
python scripts/experiments/experiment.py --config configs/experiments/sweeps/data_source_sweep.yaml --dry-run
```

---

## Estructura de directorios

Los YAML de experimentos se guardan en:

```text
configs/experiments/
  baselines/
  sweeps/
  ablations/
```

Las salidas se escriben en:

```text
outputs/experiments/
  suite_name/
    suite_metadata.json
    experiment_index.csv
    all_seed_results.csv
    config_level_summary.csv
    runs/
      config_id/
        config_metadata.json
        seed_summary.csv
        aggregate_summary.json
        seeds/
          seed_1/
            resolved_config.yaml
            run_config.json
            train.log
            status.json
            seed_result.json
            config_id_seed1/
              seed_1/
                metrics_final.json
                test_metrics.json
                train_confusion_matrices.json
                val_confusion_matrices.json
                test_confusion_matrices.json
                train_bag_confusion_matrix.csv
                train_patch_confusion_matrix.csv
                val_bag_confusion_matrix.csv
                val_patch_confusion_matrix.csv
                test_bag_confusion_matrix.csv
                test_patch_confusion_matrix.csv
                checkpoints/
```

El directorio anidado lo crea el script de entrenamiento. El scheduler escribe
ademas un `seed_result.json` compacto en el directorio de la semilla para que
los CSV de la suite puedan agregarse de forma fiable.

---

## Estructura YAML

Todas las suites siguen esta forma general:

```yaml
experiment_name: topk_fraction_sweep
experiment_type: sweep
description: "Sweep top-k fraction from 0.01 to 0.10"

base_config: configs/train/default.yaml
seeds: [1, 2, 3]

sweep:
  mode: grid
  parameters:
    pooler.name: ["topk"]
    pooler.k_mode: ["fraction"]
    pooler.k: [0.01, 0.03, 0.05, 0.10]

execution:
  device: cuda
  gpus: [0]
  max_parallel_per_gpu: 1
  max_parallel_total: 1
  continue_on_error: true

output_root: outputs/experiments
```

Las claves de `sweep.parameters` se aplican al YAML final de entrenamiento.
Por ejemplo, `pooler.name` se traduce a `model.pooler.name`, mientras que
`lr`, `batch_size`, `preprocessed_root` o `patch_label` se aplican directamente.

---

## Tipos de experimento

Los patrones soportados son:

- `baseline`: una configuracion repetida con todas las semillas.
- `sweep`: barrido en rejilla de uno o varios hiperparametros.
- `pooler_comparison`: comparacion de modulos de pooling.
- `model_comparison`: comparacion de familias de modelos registradas en NNAF.
- `ablation`: estudios de ablacion por caracteristica o grupo de caracteristicas.
- `data_source_sweep`: comparacion de diferentes raices de preprocesado o listas de split.

La expansion de suites esta en `src/nnaf/experiments/config.py` y la ejecucion
en `src/nnaf/experiments/scheduler.py`.

---

## Barridos sobre raíz preprocesada (Preprocessed Root Sweep)

Un barrido sobre raíces preprocesadas responde a la pregunta: "si mantengo fijo
el modelo, ¿cambia el resultado según la configuración de preprocesado?" Es
esencial para comparar distintas resoluciones de malla, estrategias de
extracción de parches o configuraciones de preprocesado.

**Tipo de experimento:** `dataset_sweep` (también acepta `root_sweep` o
`preprocessed_root_sweep`).

### ¿Por qué barrer sobre raíces preprocesadas?

Puedes tener las mismas proteínas preprocesadas con distintas configuraciones:

- Distintas resoluciones de malla (densidad MSMS 0.5, 1.0, 1.5)
- Distinta extracción de parches (K vecinos más cercanos vs todos)
- Distintos cálculos de features
- Distintas estrategias de etiquetado

Un sweep sobre raíces entrena el mismo modelo en cada raíz, permitiendo
comparar qué preprocesado funciona mejor.

### Sintaxis YAML

Se soportan tres modos equivalentes:

**Modo 1 — Lista explícita de runs (recomendado, más legible):**

```yaml
experiment_type: dataset_sweep

dataset_sweep:
  runs:
    - run_id: "res_0_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_0_5"
        root_alias: "res_0_5"

    - run_id: "res_1_0"
      set:
        root_dir: "outputs/preprocess/zinc_res_1_0"
        root_alias: "res_1_0"

    - run_id: "res_1_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_1_5"
        root_alias: "res_1_5"
```

**Modo 2 — Lista compacta alias+path:**

```yaml
dataset_sweep:
  parameter: "root_dir"
  alias_key: "root_alias"
  values:
    - alias: "res_0_5"
      path: "outputs/preprocess/zinc_res_0_5"
    - alias: "res_1_0"
      path: "outputs/preprocess/zinc_res_1_0"
```

**Modo 3 — Diccionario genérico (cada clave sobrescribe la config):**

```yaml
dataset_sweep:
  values:
    - root_dir: "outputs/preprocess/zinc_res_0_5"
      root_alias: "res_0_5"
    - root_dir: "outputs/preprocess/zinc_res_1_0"
      root_alias: "res_1_0"
```

### Listas train/val/test por raíz

Por defecto, todas las raíces comparten las mismas listas de proteínas
definidas en `base_config`. Si una raíz tiene proteínas diferentes (porque
algunos preprocesados fallaron), puedes especificar listas por raíz:

```yaml
dataset_sweep:
  runs:
    - run_id: "res_0_5"
      set:
        root_dir: "outputs/preprocess/zinc_res_0_5"
        root_alias: "res_0_5"
        train_dataset: "outputs/preprocess/zinc_res_0_5/lists/train.txt"
        validation_dataset: "outputs/preprocess/zinc_res_0_5/lists/val.txt"
```

Las listas por raíz sobrescriben las globales.

### Run IDs y nomenclatura

Cuando se define `root_alias`, los directorios de run usan el alias en lugar de
IDs auto-generados:

```
outputs/experiments/preprocessed_root_sweep/runs/res_0_5/seeds/seed_1/
outputs/experiments/preprocessed_root_sweep/runs/res_0_5/seeds/seed_2/
outputs/experiments/preprocessed_root_sweep/runs/res_1_0/seeds/seed_1/
...
```

### Validación de raíces

Antes de lanzar ningún entrenamiento, el sistema valida cada raíz preprocesada:

- El directorio raíz existe
- Los IDs de proteínas requeridos están presentes
- Los archivos de features existen
- Las etiquetas existen (si se requieren)
- Los archivos de índices de parche existen (si se usa vertex pooling)
- Compatibilidad de features con `data.features`

Los errores de validación detienen toda la suite — no se malgasta tiempo
entrenando con datos incompletos. Los avisos se registran pero no detienen la
ejecución.

Se genera `root_validation_summary.csv` en el directorio de la suite.

### Vertex pooling usa la raíz correcta

Esto es crítico. Cuando se activa vertex pooling, el sistema lee
`patch_indices`, `patch_mask`, `patch_distances` y los PLY de superficie **de
la misma raíz preprocesada usada para el entrenamiento**. El sistema registra
`vertex_pooling_source_root` en los metadatos de evaluación para garantizar
trazabilidad.

Si la raíz usada en evaluación no coincide con la de entrenamiento, se lanza
un error.

### Recalcular vertex pooling sin reentrenar

Si tienes predicciones de parche guardadas y quieres recalcular las
predicciones a nivel de vértice (por ejemplo, con distintas estrategias),
usa `evaluate_checkpoint.py`:

```bash
# Un solo run:
python scripts/evaluate_checkpoint.py --run_dir outputs/experiments/mesh_sweep/res_1_0/seed_1 --data_root outputs/preprocess/zinc_res_1_0 --vertex_pooling --vertex_pooling_strategies central,mean,max

# Procesar toda la suite (todos los configs, mejor seed):
python scripts/evaluate_checkpoint.py --process-suite outputs/experiments/mesh_sweep --data_root outputs/preprocess/zinc_res_1_0 --dataset val --vertex_pooling --export_plys
```

### Generar PLYs desde la mejor seed de cada config

Si el experimento se entreno o evaluo sin exportar PLYs, usa
`scripts/generate_plys.py`. El script recorre la suite, lee
`aggregated/best_seed.json` en cada config, carga el checkpoint de esa seed y
escribe PLYs para el split indicado.

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0
```

Si las rutas guardadas en `config.json` pertenecen a otra maquina, pasa las
rutas reales de datos:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --root-dir /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000 --val-dataset /home/davidi.lubian/modern_masif/data/datasets/Zn/val.txt --normalization-stats-path /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000/normalization_stats.json --dataset val --gpu 0
```

Usa `--force` cuando ya existan metricas de vertex pooling pero no se hubieran
exportado los PLYs. Usa `--configs cfg_000 cfg_003` para exportar solo configs
concretas. Los PLYs se guardan en
`runs/<cfg>/ply_exports/vertex_pooling/per_protein_vertex_ply/`.

El script es compatible con las features Zn v2. Lee la lista de features usadas
desde `hparams.json` y los nombres reales de canales desde
`precompute/_input_feat_names.npy`, por lo que campos como
`feat_zn_lewis_strict`, `feat_ched_constellation_score` y
`feat_aaidx_CHAM820101_polarizability` se conservan cuando existen en
`_input_feat.npy`.

### Comparación de resultados entre raíces

Los summaries del experimento (`experiment_index.csv`, `seed_summary.csv`)
incluyen columnas `root_alias` y `preprocessed_root`. Agrupa por raíz para
comparar:

- Bag AUROC/AUPRC por raíz
- Patch AUROC/AUPRC por raíz
- Vertex AUROC/AUPRC por raíz (si se activó vertex pooling)
- Tiempo de entrenamiento por raíz (compromiso coste vs. precisión)

### Seguimiento de coste computacional

Cada run registra:
- `train_duration_seconds`: tiempo total de entrenamiento
- `n_vertices_mean`, `n_patches_mean`: tamaño medio de proteína en esta raíz
- `mean_patch_size`: media de vértices por parche

Usa estos datos para decidir si una resolución de malla más fina justifica
su coste computacional adicional.

### YAML de ejemplo

Ver `scripts/Train/experiments/preprocessed_root_sweep.yaml` para un ejemplo
completo y funcional.

---

## Ejecucion paralela sensible a recursos

El scheduler de experimentos puede lanzar varios entrenamientos simultaneos en
la misma GPU. El limite manual se controla con:

```yaml
execution:
  gpus: [0, 1]
  max_parallel_per_gpu: 20
  max_parallel_total: 40
```

Esto significa: "tengo dos GPUs y permito hasta 20 entrenamientos por GPU". Por
si solo, esto solo limita slots; no sabe si 20 entrenamientos caben en VRAM. Para
hacerlo mas seguro, activa la admision sensible a recursos:

```yaml
execution:
  resource_aware:
    enabled: true
    use_nvidia_smi: true
    memory_margin_fraction: 0.10
    min_free_memory_mib: 1024
    estimator:
      sample_proteins: 32
      patches_per_protein_percentile: 95
      base_process_mib: 1200
      dataloader_worker_mib: 120
      activation_safety_factor: 1.35
    compute:
      enabled: true
      max_compute_fraction_per_gpu: 0.95
```

Cuando esta opcion esta activada, cada clase de modelo puede exponer
`estimate_training_resources(...)`. En los modelos MIL actuales, la estimacion
usa:

- hiperparametros del modelo, como `emb_dim`, rotaciones, capas convolucionales,
  ramas separadas/unificadas y tipo de pooler;
- hiperparametros de entrenamiento, como `batch_size` y `num_workers`;
- outputs de preprocesado muestreados, especialmente `patch_indices.npy`, para
  estimar parches por proteina y vertices por parche.

El scheduler consulta `nvidia-smi` si esta disponible, reserva un margen de
seguridad y lanza solo los entrenamientos cuya memoria estimada cabe. Por
ejemplo, si pides 20 entrenamientos por GPU, cada uno se estima en 1 GiB y la
memoria libre util es de 10 GiB, el scheduler lanzara aproximadamente 9 tras
dejar margen. El numero exacto tambien depende del limite heuristico de computo
y de la memoria libre al inicio de la suite.

Limitaciones importantes:

- La VRAM se estima, no se mide exactamente. Kernels CUDA, fragmentacion del
  allocator e internals de PyTorch pueden cambiar el pico real.
- El limite de computo es heuristico. Evita una sobresuscripcion extrema, pero
  la utilizacion real depende del hardware y del pipeline de datos.
- Si un run esta cerca del limite, reduce `batch_size`, baja la concurrencia o
  aumenta `memory_margin_fraction` / `min_free_memory_mib`.

El scheduler escribe `resource_plan.json` en el directorio de la suite. Contiene
la memoria detectada en las GPUs, estimaciones por configuracion y decisiones de
reserva/liberacion, lo que ayuda a depurar posibles OOM.

### Mapeo de indices de GPU

Las GPUs indicadas en el YAML son indices **logicos**. En un cluster donde
Slurm asigna `CUDA_VISIBLE_DEVICES=2,3`, la GPU logica 0 se mapea a la GPU
fisica 2 y la logica 1 a la fisica 3. El scheduler lo detecta automaticamente
y:

- consulta `nvidia-smi` para las GPUs **fisicas** asignadas a tu usuario;
- lanza cada subproceso con `CUDA_VISIBLE_DEVICES=<id_fisico>`, de forma que
  el script de entrenamiento ve solo una GPU y usa `cuda:0`.

Si `CUDA_VISIBLE_DEVICES` no esta definida (entorno local), los indices
logicos y fisicos coinciden. El scheduler muestra el mapeo al arrancar:

```
[Scheduler] GPU mapping (inherited CUDA_VISIBLE_DEVICES=2,3):
            logical=0→physical=2 (126000MiB usable),
            logical=1→physical=3 (128000MiB usable)
```

Poner `gpus: [0]` en el YAML significa siempre "la primera GPU que me han
asignado".

### Ejecuciones que superan la estimacion de memoria

Un entrenamiento cuya VRAM estimada supera la capacidad util de todas las GPUs
se rechaza con `[resource-fail]` para evitar un OOM seguro. Si se sabe que la
estimacion es conservadora para tu modelo o dataset, se puede saltar la
comprobacion con:

```yaml
execution:
  resource_aware:
    allow_oversized_single_run: true
```

Esto permite lanzar el entrenamiento a pesar de la estimacion. El consumo real
de VRAM seguira limitado por la GPU, por lo que un OOM durante el entrenamiento
sigue siendo posible.

---

## Metricas de entrenamiento

El entrenamiento optimiza solo la etiqueta de proteina/bolsa. Los informes
pueden incluir metricas en dos niveles:

- **Nivel de bolsa**: una prediccion por proteina. El target procede de
  `binary_label` a nivel de proteina en la lista o en la metadata del
  preprocesado.
- **Nivel de parche**: una prediccion por parche, reportada solo para analisis
  de localizacion en validacion/test. Las etiquetas de parche pueden ser duras
  o suaves; para las matrices de confusion se binarizan con
  `classification_threshold`.

El umbral por defecto se define en `configs/train/default.yaml`:

```yaml
classification_threshold: 0.5
```

En entrenamiento se calculan solo metricas de bolsa. En validacion y test se
calculan tambien metricas de parche cuando existen labels de parche:

- AUROC y AUPRC cuando existen ambas clases;
- verdaderos negativos, falsos positivos, falsos negativos y verdaderos positivos;
- accuracy y balanced accuracy;
- precision, recall/sensibilidad, especificidad y valor predictivo negativo;
- F1, Matthews correlation coefficient, tasa de falsos positivos y tasa de falsos negativos.

---

## Matrices de confusion

La matriz de confusion usa esta disposicion:

```text
                 predicho negativo   predicho positivo
real negativo           TN                  FP
real positivo           FN                  TP
```

Se escriben matrices separadas a nivel de bolsa y de parche:

- `train_bag_confusion_matrix.csv`
- `train_patch_confusion_matrix.csv`
- `val_bag_confusion_matrix.csv`
- `val_patch_confusion_matrix.csv`
- `test_bag_confusion_matrix.csv`
- `test_patch_confusion_matrix.csv`

Los JSON contienen las matrices y las metricas derivadas:

- `train_confusion_matrices.json`
- `val_confusion_matrices.json`
- `test_confusion_matrices.json`

Las metricas de parche no deben interpretarse como equivalentes a las de bolsa:
una proteina aporta muchos parches. Las metricas de bolsa miden clasificacion
de proteinas; las de parche miden calidad de localizacion.

---

## Archivos generados

Archivos importantes por semilla:

- `resolved_config.yaml`: configuracion exacta tras aplicar la suite.
- `train.log`: salida del subproceso de entrenamiento.
- `status.json`: estado del scheduler, codigo de salida, duracion y ruta de metricas.
- `seed_result.json`: resumen compacto usado para agregacion.
- `metrics_final.json`: metricas finales completas.
- `test_metrics.json`: metricas de test.
- `test_predictions.pt`: predicciones y scores de parche.
- `*_confusion_matrices.json`: matrices y metricas derivadas.
- `*_bag_confusion_matrix.csv`: matriz de confusion a nivel de bolsa.
- `*_patch_confusion_matrix.csv`: matriz de confusion a nivel de parche.

Archivos globales de la suite:

- `all_seed_results.csv`: una fila por configuracion y semilla.
- `seed_summary.csv`: resumen por semillas para una configuracion.
- `aggregate_summary.json`: media/desviacion de una configuracion.
- `config_level_summary.csv`: comparacion entre configuraciones.
- `experiment_index.csv`: indice compacto para scripts y visualizadores.

---

## Como interpretar los resultados

Usa las metricas de bolsa para la pregunta principal: si una proteina se
clasifica como asociada a union de Zn. Usa las metricas de parche para evaluar
la localizacion sobre la superficie.

Comprobaciones recomendadas:

1. Revisar `val_auroc`, `val_accuracy`, `val_recall`, `val_precision`, `val_f1` y `val_kappa`. Los aliases explicitos `val/bag_*` de NNAF se siguen escribiendo para informes y matrices de confusion.
2. Mirar `test/bag_*` solo cuando el modelo ya este elegido.
3. Comparar `bag_recall` y `bag_specificity`; un modelo puede parecer bueno
   y aun asi perder positivos o sobrepredecirlos.
4. Revisar `patch_precision`, `patch_recall` y `patch_f1` para saber si la
   localizacion es demasiado amplia o demasiado conservadora.
5. Usar `data_source_sweep` para comprobar si el rendimiento depende de una
   raiz de preprocesado, un split o una estrategia de construccion concreta.

---

## Flujo de trabajo recomendado

1. Construir o elegir listas con `scripts/dataset/build_zinc_dataset.py`.
2. Ejecutar el preprocesado sobre `train.txt`, `val.txt` y `test.txt`.
3. Lanzar un baseline con attention pooling.
4. Ejecutar un sweep de origen de datos si existen varias versiones del dataset.
5. Lanzar ablations de arquitectura, pooling y caracteristicas.
6. Elegir modelos usando metricas de validacion.
7. Reportar test incluyendo matrices de confusion a nivel de bolsa y parche.
