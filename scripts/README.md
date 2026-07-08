# Scripts de MaSIF Modernizado

Esta carpeta contiene los puntos de entrada del repositorio. La experimentación
activa se hace con el sistema nuevo:

```bash
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml
```

También se aceptan múltiples configs secuencialmente:

```bash
python scripts/Train/experiment.py --config sweep_A.yaml sweep_B.yaml sweep_C.yaml
```

## Preprocesado (script unificado)

**`scripts/Precompute/precomputeProtein.py`** — punto de entrada único para TODO el preprocesado:

```bash
# Proteína individual
python scripts/Precompute/precomputeProtein.py -p 1ABC_A --output-root out/zinc --zn

# Lista de proteínas (multi-hilo)
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn

# Con subsampling de parches
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn --patch-subsample stride:3

# Barrido (sweep): genera múltiples datasets
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --sweep --mesh-range 1.0 1.7 0.1 --patch-subsamples all stride:3 grid:4 --zn

# Solo subsampling (sin re-preprocesar)
python scripts/Precompute/precomputeProtein.py --subsample-only --output-root out/zinc_mr1.0 --patch-subsample stride:2
```

**Patrones de subsampling** (`--patch-subsample`):
| Patrón | Descripción |
|---|---|
| `all` | Sin subsampling (1 parche por vértice) |
| `stride:N` | 1 de cada N vértices como centro de parche |
| `random_fraction:F` | Fracción aleatoria F (0 < F ≤ 1) |
| `random_exclusion:K` | Aleatorio, excluye K vecinos, repite |
| `grid:K` | Farthest-point sampling (~1/K parches, cobertura uniforme) |

## Evaluación (script unificado)

**`scripts/evaluate_checkpoint.py`** — punto de entrada único para TODA la
evaluación, absorbiendo `generate_plys.py` y `Evaluate/export_vertex_predictions.py`:

```bash
# Evaluar un checkpoint individual
python scripts/evaluate_checkpoint.py --run_dir trained_models/exp_x/run_1 --data_root outputs/preprocess/zinc_mr1.0 --split val

# Con vertex pooling y exportación de PLYs
python scripts/evaluate_checkpoint.py --run_dir trained_models/exp_x/run_1 --data_root outputs/preprocess/zinc_mr1.0 --split val --vertex_pooling --vertex_pooling_strategies central,mean,max,distance_weighted_mean --export_plys

# Procesar TODA una suite (todos los configs, mejor seed cada uno)
python scripts/evaluate_checkpoint.py --process-suite outputs/experiments/mesh_sweep --data_root outputs/preprocess/zinc_mr1.0 --dataset val --vertex_pooling --export_plys

# Combinar predicciones de múltiples seeds
python scripts/evaluate_checkpoint.py --run_dir outputs/experiments/exp_x/runs/cfg_000 --data_root outputs/preprocess/zinc_mr1.0 --multi-seed

# Con evaluación estratificada
python scripts/evaluate_checkpoint.py --run_dir trained_models/exp_x/run_1 --data_root outputs/preprocess/zinc_mr1.0 --split val --strata-file audit_output/strata_assignments.csv
```

**Vertex pooling en YAML de experimentos** — se configura directamente, sin
necesidad de scripts externos:

```yaml
evaluation:
  vertex_pooling:
    enabled: true
    strategies:
      - central
      - mean
      - max
      - distance_weighted_mean
    export_ply: true
```

El entrenamiento genera automáticamente predicciones por vértice y PLYs para
las estrategias seleccionadas.

Si una suite ya fue entrenada con exportacion de PLYs desactivada, usa
`scripts/generate_plys.py` para procesar cada config, escoger la mejor seed
guardada en `aggregated/best_seed.json` y escribir los PLYs sin reentrenar:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0
```

Con rutas absolutas de otra maquina:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --root-dir /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000 --val-dataset /home/davidi.lubian/modern_masif/data/datasets/Zn/val.txt --normalization-stats-path /home/davidi.lubian/modern_masif/data/data_preparation/mr1p0_psstride3_r6p0_s1000/normalization_stats.json --dataset val --gpu 0 --force
```

Los PLYs quedan en
`runs/<cfg>/ply_exports/vertex_pooling/per_protein_vertex_ply/`. Las features
nuevas Zn v2 se nombran desde `precompute/_input_feat_names.npy`, por lo que
aparecen como `feat_zn_lewis_strict`, `feat_ched_constellation_score`,
`feat_aaidx_CHAM820101_polarizability`, etc.

## Entrenamiento y experimentos

- `scripts/Train/train.py`: entrada fina para un entrenamiento directo. Usa
  `argparse`, permite elegir modelo, GPU, pooler, seeds y evaluación posterior.
- `scripts/Train/experiment.py`: entrada recomendada para suites
  reproducibles. Lee YAML/JSON/TOML/Python declarativo, acepta múltiples
  `--config`, y genera resultados homogéneos para `ply-viewer`.
- `scripts/Train/experiments/`: ejemplos de suites (`topk_sweep`,
  `topk_ratio_sweep`, `pooler_comparison`, `preprocessed_root_sweep`, etc.).

## Auditoría de datasets

- `scripts/Analysis/audit_preprocessed_dataset.py`: genera métricas completas
  por proteína, comparaciones positivo/negativo, figuras SVG e informe.
- Ver `docs/dataset_audit.es.md` para detalles.

## Otros scripts

- `scripts/Precompute/`: scripts de preprocesado (`precomputeProtein.py` es el principal; `createDataset.py` para generar datasets balanceados).
- `scripts/Test/`: scripts de test histórico.
- `scripts/visulize.py`: visualización individual de proteínas.

## Ejemplos

```bash
# Preprocesado: barrido de malla + patrones de parche
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --sweep --mesh-range 1.0 1.5 0.5 --patch-subsamples all stride:3 grid:4 --zn

# Sweep de raíces preprocesadas
python scripts/Train/experiment.py --config scripts/Train/experiments/preprocessed_root_sweep.yaml --gpus 0,1

# Evaluación de toda la suite con PLYs
python scripts/evaluate_checkpoint.py --process-suite outputs/experiments/mesh_sweep --data_root out/zinc_mr1p0_psall --dataset val --vertex_pooling --export_plys --gpu 0
```

Parar una suite en ejecucion:

```bash
python scripts/Train/experiment.py --config scripts/Train/experiments/pooling/topk_ratio_sweep.yaml --stop
```

Cada suite escribe un `experiment.pid` mientras esta corriendo. `--stop` lee ese
PID, usa el `pgid` guardado para parar tambien los entrenos hijos, y envia
`SIGTERM` al grupo de procesos. Si algun proceso queda vivo, usa `--force-stop`
para escalar a `SIGKILL`; despues se puede relanzar con `--resume`.
