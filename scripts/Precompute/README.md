# Scripts de preprocesado

Estos scripts cubren todo el pipeline previo al entrenamiento: descarga del PDB,
protonacion, triangulacion de la superficie, calculo de features por vertice,
subsampling de parches, features adicionales (Zn Lewis donor) y obtencion de
datasets de proteinas con/sin binding site.

## Contenido

| Script | Proposito |
|---|---|
| `precomputeProtein.py` | **Punto de entrada unico** para TODO el preprocesado: proteina individual, lista de proteinas, barridos (sweep) y subsampling. |
| `createDataset.py` | Consulta una base de datos de proteinas, las analiza y guarda listas equilibradas de proteinas positivas y negativas para el dataset de Zn. |
| `slurms/` | Versiones SLURM de los scripts. Revisar los recursos solicitados en cada `.slurm` antes de lanzarlo. |

---

## `precomputeProtein.py` — punto de entrada unico

Unifica toda la funcionalidad de preprocesado en un solo script. Soporta:

- **Proteina individual:** `-p 1ABC_A`
- **Lista de proteinas:** `-f data/Zn/train.txt`
- **Barrido de parametros:** `--sweep` (genera multiples datasets)
- **Subsampling de parches:** `--patch-subsample stride:3`
- **Feature Zn Lewis donor:** `--zn-lewis-donor`
- **Subsampling-only:** `--subsample-only` (sobre datos ya preprocesados)
- **Multi-hilo:** `--num-workers 8`

### Modos de uso

```bash
# Proteina individual
python scripts/Precompute/precomputeProtein.py -p 1ABC_A --output-root out/mi_dataset --zn

# Lista de proteinas (multi-hilo, 8 workers)
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn --num-workers 8

# Con subsampling de parches (1 de cada 3 vertices)
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0_stride3 --zn --patch-subsample stride:3

# Con feature Zn Lewis donor
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn --zn-lewis-donor

# Solo subsampling (sin re-preprocesar): aplica stride:2 a un dataset ya existente
python scripts/Precompute/precomputeProtein.py --subsample-only --output-root out/zinc_mr1.0 --patch-subsample stride:2
```

### Argumentos principales

| Argumento | Default | Descripcion |
|---|---|---|
| `-p`, `--protein` | — | ID de una proteina (ej: `1ABC_A`) |
| `-f`, `--file` | — | Archivo `.txt` con un ID por linea |
| `--output-root` | `MODERN_MASIF_HOME` | Directorio raiz donde se guardan los datos preprocesados |
| `-r`, `--patch-radius` | `12.0` | Radio de los parches en A |
| `-s`, `--max-shape-index` | `200` | Nº maximo de vertices por parche |
| `-m`, `--mesh-resolution` | `1.7` | Densidad de la malla MSMS. Valores menores -> malla mas fina |
| `--zn` | `false` | Activa el calculo de etiquetas de zinc |
| `--num-workers` | `4` | Nº de procesos en paralelo para listas de proteinas |
| `--force` | `false` | Re-procesa aunque ya exista la salida |
| `--debug` | `false` | Modo debug |

### Subsampling de parches (`--patch-subsample`)

Reduce el numero de parches seleccionando que vertices se usan como centro.
Se aplica **despues** del precompute de masif, reescribiendo todos los arrays.

| Patron | Descripcion | Ejemplo |
|---|---|---|
| `all` | Sin subsampling (1 parche por vertice) | — |
| `stride:N` | 1 de cada N vertices | `stride:3` -> ~33% de parches |
| `stride:N:O` | Como stride, empezando en offset O | `stride:5:2` |
| `random_fraction:F` | Fraccion aleatoria F (0 < F <= 1) | `random_fraction:0.5` -> ~50% |
| `random_exclusion:K` | Aleatorio, excluye K vecinos mas cercanos, repite | `random_exclusion:8` |
| `grid:K` | Farthest-point sampling, ~1/K de parches con cobertura uniforme | `grid:4` -> ~25% |

### Como funciona cada patron de subsampling

Todos los patrones operan sobre los **centros de parche** (coordenadas `_X, _Y, _Z`).
Se selecciona un subconjunto de indices y se reescriben **todos** los arrays
del directorio `precompute/` para contener solo esos parches.

#### `stride:N[:O]`

Recorre los parches en orden (0, 1, 2, ...) y se queda con uno de cada N,
empezando en el offset O (por defecto 0). Es deterministico.

```
Indices: [O, O+N, O+2N, O+3N, ...]
Ejemplo stride:3 -> [0, 3, 6, 9, ...]
Ejemplo stride:5:2 -> [2, 7, 12, 17, ...]
```

#### `random_fraction:F`

Selecciona `floor(n_patches * F)` parches al azar con probabilidad uniforme,
sin reemplazo. Usa `numpy.random.RandomState` con la semilla configurable
(`--patch-subsample-seed`).

#### `random_exclusion:K`

Algoritmo greedy:
1. Se elige un parche al azar entre los no seleccionados ni excluidos.
2. Se marcan como excluidos sus K vecinos mas cercanos (por distancia euclidea
   entre centros de parche).
3. Se repite hasta que no quedan parches disponibles.

Esto produce una cobertura aproximadamente uniforme evitando que dos parches
seleccionados esten demasiado juntos. K=0 equivale a `random_fraction:1.0`
(se seleccionan todos).

#### `grid:K`

Farthest-point sampling (FPS) sobre los centros de parche:
1. Se elige un primer parche al azar.
2. En cada iteracion, se selecciona el parche cuya distancia minima a cualquier
   parche ya seleccionado sea **maxima** (el punto mas alejado de todos los ya elegidos).
3. Se repite hasta alcanzar `n_patches / K`.

Esto garantiza una cobertura espacial uniforme de la superficie proteica,
similar a un muestreo por cuadricula pero adaptado a la geometria 3D real.

```bash
# Ejemplos de subsampling
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --zn --patch-subsample stride:2
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --zn --patch-subsample grid:4
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --zn --patch-subsample random_fraction:0.5 --patch-subsample-seed 123
```

El subsampling guarda `_subsample_metadata.json` en cada `precompute/` con
`n_original_patches`, `n_kept_patches` y el patron usado. Si se re-ejecuta con
el mismo patron, se salta (no re-subsamplea).

### Ground truth de Zn: como se generan las etiquetas

Las etiquetas Zn se calculan en dos fases:

#### Fase 1: triangulacion (`pdb_extract_and_triangulate.py`)

1. Se parsea el PDB separando atomos de Zn (HETATM ZN) y atomos pesados de proteina.
2. Para cada atomo de Zn con `occupancy >= zn_min_occupancy` (default 0.5):
   - Se buscan atomos de proteina a distancia `<= zn_coordination_distance` (default 3.0 A).
   - Esos atomos se agrupan por residuo. Si hay `>= zn_min_coordinating_residues` (default 3)
     residuos distintos coordinando, el sitio de Zn se considera **valido**.
   - Si `zn_reject_interchain_sites=true`, se rechazan sitios cuyos residuos
     coordinantes pertenezcan a mas de una cadena.
3. Para cada sitio de Zn valido:
   - Los vertices de la malla a distancia `<= zn_site_radius` (default 6.0 A) del Zn
     se etiquetan como **positivos** (1.0).
   - Los vertices a distancia `<= zn_coord_atom_site_radius` (default 4.0 A) de los
     atomos coordinantes tambien se etiquetan como positivos.
4. Las etiquetas se guardan en el PLY como propiedad `zn_labels` por vertice.

#### Fase 2: precompute (`precompute.py`)

1. `read_data_from_surface()` lee el PLY y para cada parche (centrado en un vertice)
   recolecta los vecinos dentro del radio de parche.
2. Las etiquetas Zn por vertice se agregan a nivel de parche: si un parche contiene
   al menos un vertice con `zn_label == 1.0`, el parche se etiqueta como positivo.
3. Las etiquetas por parche se guardan en `precompute/_zn_labels.npy`.

#### Parametros de Zn

| Argumento | Default | Descripcion |
|---|---|---|
| `--zn` | `false` | Activa el calculo de etiquetas Zn |
| `--zn-coordination-distance` | `2.5` | Distancia maxima Zn-protein atom para considerar coordinacion (A) |
| `--zn-min-coordinating-residues` | `3` | Minimo de residuos coordinando Zn para sitio valido |
| `--zn-min-occupancy` | `0.5` | Ocupancia minima del Zn para ser considerado |
| `--zn-reject-interchain-sites` | `false` | Rechaza sitios Zn con residuos de multiples cadenas |
| `--zn-site-radius` | `5.0` | Radio alrededor del Zn para etiquetar vertices (A) |
| `--zn-coord-atom-site-radius` | `3.0` | Radio alrededor de atomos coordinantes para etiquetar vertices (A) |

**Nota:** Una proteina se considera **positiva** si tiene al menos un vertice
con `zn_label == 1.0`. El `createDataset.py` aplica filtros adicionales
(minimo de vertices positivos, maximo ratio, etc.) para decidir que proteinas
entran en el dataset final.

### Caracteristicas Zn v2 y campos que aparecen en el visor PLY

`--zn-surface-features-v2` anade un conjunto modular de canales quimicos y
geometricos orientados a Zn. El visor PLY muestra todos los campos guardados por
vertice, pero esa lista no equivale automaticamente a las features que usa un
modelo. El entrenamiento debe usar el orden de `precompute/_input_feat_names.npy`
y la configuracion del experimento.

En la salida final de precompute, todas las features de entrada estan en un
unico archivo: `precompute/_input_feat.npy`. Los nombres de columnas estan en
`precompute/_input_feat_names.npy`. No hace falta leer un `.npy` separado para
las nuevas features v2.

Campos habituales:

| Campo | Tipo | Uso recomendado |
|---|---|---|
| `charge`, `hbond`, `hphob` | MaSIF base | Baseline. |
| `zn_label`, `zn_labels` | Ground truth | Solo visualizacion/evaluacion. Nunca usar como input. |
| `zn_lewis_strict` | Lewis estricto CHED | Primer canal v2 recomendado. |
| `zn_N_density`, `zn_O_density`, `zn_S_density` | Densidades estrictas separadas | Ablations y diagnostico. |
| `zn_ched_density`, `zn_specificity_ratio` | Quimica CHED/polaridad | Experimental, revisar visualmente. |
| `ca_local_compactness` | Compactacion C-alpha general | Control/experimental; puede capturar estructura global. |
| `ched_ca_compactness`, `ched_constellation_score` | Compactacion CHED | Recomendado como segundo grupo v2. |
| `aaidx_*` | AAindex proyectado | Usar solo si se proporciono AAindex con `--zn-v2-aaindex-path` o `--zn-v2-aaindex-values-path`. |

Si se ejecuta `--zn-surface-features-v2` sin fuente AAindex, las ejecuciones
nuevas no escriben canales `aaidx_*`. Si ves canales AAindex en una salida
antigua creada sin AAindex, probablemente son placeholders a cero; regenera con
`--force`.

Orden de ablation recomendado: primero `masif_base`, despues
`base_plus_zn_v2_strict`, despues `base_plus_zn_v2_ca`, luego
`base_plus_zn_v2_nos`, y finalmente AAindex o todos los canales solo si quieres
una comparacion completa.

Tambien puedes elegir canales concretos en cualquier YAML de experimentos:

```yaml
features:
  mode: all
  group: masif_base
  include: [zn_lewis_strict]
```

o entrenar solo con una feature:

```yaml
features:
  mode: only
  features: [ched_constellation_score]
```

El YAML `scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml` contiene
ejemplos listos para barrer estos conjuntos.

La normalizacion recomendada es dejar las features v2 sin normalizacion por
proteina (`--zn-v2-normalization none`) y generar `normalization_stats.json`
con `--compute-stats data/datasets/Zn/train.txt`. Ese JSON se calcula solo con
train y ya incluye las nuevas columnas presentes en `_input_feat.npy`.

### Modo sweep (`--sweep`)

Genera multiples datasets en una sola ejecucion barriendo combinaciones de
parametros. Utiliza `itertools.product` sobre todas las combinaciones.

```bash
# Barrer resoluciones de malla + patrones de subsampling
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt \
  --output-root out/zinc --sweep \
  --mesh-range 1.0 1.7 0.1 \
  --patch-subsamples all stride:2 stride:3 grid:4 \
  --zn

# Con lista explicita en vez de rango
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt \
  --output-root out/zinc --sweep \
  --mesh-resolutions 1.0 1.3 1.5 1.7 \
  --patch-subsamples all stride:3 \
  --zn

# Tambien se pueden barrer radios de parche y shape_index
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt \
  --output-root out/zinc --sweep \
  --mesh-resolutions 1.0 1.5 \
  --patch-radii 9.0 12.0 15.0 \
  --max-shape-indices 100 200 300 \
  --zn
```

**Parametros de sweep:**

| Argumento | Descripcion |
|---|---|
| `--sweep` | Activa el modo barrido |
| `--mesh-resolutions 1.0 1.3 1.5` | Lista explicita de resoluciones |
| `--mesh-range 1.0 1.7 0.1` | Rango: inicio, fin, paso |
| `--patch-subsamples all stride:2 grid:4` | Lista de patrones de subsampling |
| `--patch-radii 9.0 12.0 15.0` | Lista de radios de parche |
| `--max-shape-indices 100 200 300` | Lista de shape indices maximos |

**Estructura de salida del sweep:**

```
out/zinc/
  mr1p0_psall/            # mesh=1.0, subsample=all
  mr1p0_psstride2/        # mesh=1.0, subsample=stride:2
  mr1p3_psall/            # mesh=1.3, subsample=all
  mr1p3_psgrid4/          # mesh=1.3, subsample=grid:4
  ...
```

### Feature Zn Lewis donor (`--zn-lewis-donor`)

Calcula un score por vertice que estima la propension local de la superficie a
coordinar Zn(2+), basado en la teoria acido-base de Lewis. **No usa ground truth
de Zn** — solo la estructura proteica (PDB) y la malla superficial.

**Formula:** `ZnLewis(v) = log(1 + Sum_a w(a) * exp(-d^2/(2*sigma^2)))` para `d <= cutoff`

**Pesos atomicos:** CYS SG=1.00, HIS ND1/NE2=0.90, ASP OD1/OD2=0.75,
GLU OE1/OE2=0.75, MET SD=0.40, ASN OD1=0.35, GLN OE1=0.35,
SER/THR/TYR OH=0.25, backbone O=0.15, backbone N=0.05.

```bash
# Activar la feature. Se anade como una columna mas dentro de precompute/_input_feat.npy.
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn --zn-lewis-donor

# Con sigma y cutoff personalizados
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc_mr1.0 --zn --zn-lewis-donor --zn-lewis-sigma 1.5 --zn-lewis-cutoff 8.0

# En modo sweep
python scripts/Precompute/precomputeProtein.py -f data/Zn/all.txt --output-root out/zinc --sweep --mesh-range 1.0 1.5 0.5 --patch-subsamples all stride:3 --zn --zn-lewis-donor
```

| Argumento | Default | Descripcion |
|---|---|---|
| `--zn-lewis-donor` | `false` | Activa el calculo de la feature |
| `--zn-lewis-sigma` | `2.0` | Sigma gaussiana en A |
| `--zn-lewis-cutoff` | `6.0` | Distancia maxima de contribucion en A |

La feature tambien puede calcularse como modulo independiente:

```bash
python -m core.features.zn_lewis_donor --mesh protein.ply --pdb protein.pdb --out scores.npy
```

**Importante:** Antes de calcular la feature, se ignoran todos los HETATM,
metales, ligandos y Zn del PDB. Solo se usan atomos `ATOM` estandar.

### Modo `--subsample-only`

Aplica exclusivamente el subsampling de parches a un dataset **ya preprocesado**,
sin re-ejecutar el precompute:

```bash
python scripts/Precompute/precomputeProtein.py --subsample-only \
  --output-root out/zinc_mr1.0 --patch-subsample stride:2
```

---

## `createDataset.py`

Consulta una base de datos de proteinas, las analiza y guarda listas de
proteinas positivas y negativas para el dataset, equilibrando ambas clases.

Argumentos principales:

| Argumento | Default | Descripcion |
|---|---|---|
| `--output_dir` | — | Directorio de salida para las listas |
| `--target_pos` | `1000` | Nº de proteinas positivas |
| `--target_neg` | `1000` | Nº de proteinas negativas |
| `--target_total` | — | Total (positivas + negativas), ignora target_pos/neg |
| `--workers` | `16` | Nº de procesos en paralelo |
| `--seed` | `42` | Semilla para aleatorizacion |
| `--resume` | `false` | Reanuda un proceso anterior |
| `--train_fraction` | `0.70` | Fraccion para train |
| `--val_fraction` | `0.15` | Fraccion para val (resto -> test) |

---

## Variables de entorno

Todos estos scripts asumen que `MODERN_MASIF_HOME` esta definido y que las
herramientas externas (`MSMS_BIN`, `PDB2PQR_BIN`, `APBS_BIN`) estan en su
sitio. El script `installation/install.sh` deja todo configurado al activar
el entorno conda.

Si se usa `--output-root`, los datos se guardan en esa ruta en lugar de
`$MODERN_MASIF_HOME/data/data_preparation/...`. Esto permite tener multiples
datasets preprocesados con distintos parametros sin mezclarlos.
