# Modern MaSIF

**Aprendizaje geométrico sobre superficies de proteínas para estudiar sitios de unión a zinc.**

Este repositorio contiene una versión modernizada de MaSIF orientada a un caso de
estudio concreto: representar proteínas como superficies moleculares, calcular
propiedades geométricas y químicas por vértice, entrenar modelos de aprendizaje
profundo sobre parches locales y visualizar las predicciones sobre la propia
superficie 3D.

![Predicción de sitio Zn sobre superficie 1HUH](docs/assets/readme/viewer_1huh_prediction_mean.png)

| Área | Implementado |
|---|---|
| Datos biológicos | Descarga PDB, extracción por cadena, superficie molecular, etiquetas Zn y particiones train/val/test |
| Superficie | Mallas PLY generadas con MSMS, regularización PyMeshLab y propiedades físico-químicas por vértice |
| Aprendizaje | MaSIF moderno con PyTorch, PyTorch Lightning, Multiple Instance Learning y experimentos reproducibles |
| Química Zn | Canales CHED, densidades N/O/S, compactación local, especificidad y AAIndex opcional |
| Evaluación | Métricas por proteína, por parche, por vértice, exportación PLY y auditoría de sesgos del dataset |
| Visualización | [`ProteinViewer`](https://github.com/DavidLubianMuniz/ProteinViewer) para inspeccionar features, ground truth, predicciones y errores sobre la proteína |

## Índice

- [Qué problema resuelve](#qué-problema-resuelve)
- [Cómo está organizado el repositorio](#cómo-está-organizado-el-repositorio)
- [Pipeline completo](#pipeline-completo)
- [Representación biológica y química](#representación-biológica-y-química)
- [Modelos implementados](#modelos-implementados)
- [Resultados y visualización](#resultados-y-visualización)
- [Auditoría del dataset](#auditoría-del-dataset)
- [Uso rápido](#uso-rápido)
- [Rutas útiles](#rutas-útiles)

## Qué problema resuelve

El objetivo es detectar y analizar regiones de superficie compatibles con unión
a zinc. En lugar de trabajar solo con la secuencia, el repositorio convierte cada
cadena proteica en una malla 3D y proyecta sobre ella información geométrica,
físico-química y química específica de coordinación metálica.

En términos prácticos:

| Concepto | En este repositorio |
|---|---|
| Proteína | Una cadena PDB, por ejemplo `1HUH_A` |
| Superficie | Malla triangular con vértices, caras y propiedades escalares |
| Parche | Vecindario local alrededor de un vértice de la superficie |
| Etiqueta Zn | Vértices o parches cercanos a un sitio Zn válido |
| Bag MIL | Conjunto de parches de una proteína completa |
| Predicción | Probabilidad de proteína positiva y mapa por vértice/parche |

La parte biológica es importante, pero el foco del proyecto es de ingeniería
informática: preparar datos reproducibles, diseñar features interpretables,
entrenar modelos comparables, auditar sesgos y construir herramientas de
visualización que permitan entender qué está aprendiendo el sistema.

## Cómo está organizado el repositorio

| Ruta | Contenido |
|---|---|
| [`src/core`](src/core) | Código principal de modelos, datasets, entrenamiento, evaluación y experimentos |
| [`src/masif`](src/masif) | Pipeline MaSIF adaptado: PDB, triangulación, features de superficie y precompute |
| [`scripts/Precompute`](scripts/Precompute) | Entrada unificada para generar superficies, features, etiquetas Zn y parches |
| [`scripts/Train`](scripts/Train) | Entrenamiento directo y suites experimentales reproducibles |
| [`scripts/Analysis`](scripts/Analysis) | Auditoría de datasets preprocesados, métricas de tamaño/forma y sesgos |
| [`scripts/generate_plys.py`](scripts/generate_plys.py) | Exportación de PLYs con predicciones por vértice desde checkpoints existentes |
| [`data/datasets`](data/datasets) | Listas `train`, `val`, `test`, positivas y negativas |
| [`docs`](docs) | Documentación técnica y figuras auxiliares |
| [`installation`](installation) | Instalación local o en cluster |

## Pipeline completo

![Resumen del método MaSIF](docs/assets/readme/masif_method.png)

El flujo de trabajo separa claramente preparación de datos, entrenamiento,
evaluación y visualización.

1. **Selección de proteínas.** Se parte de listas de cadenas PDB positivas y
   negativas, por ejemplo en [`data/datasets/Zn`](data/datasets/Zn).
2. **Descarga y preparación estructural.** Se descarga la estructura, se extrae
   la cadena objetivo y se prepara una versión compatible con el pipeline.
3. **Superficie molecular.** MSMS genera una malla triangular de la superficie
   accesible al solvente; PyMeshLab ayuda a regularizar la malla.
4. **Features por vértice.** Se calculan propiedades geométricas y
   físico-químicas como curvatura, carga, hidrofobicidad y potencial de puente
   de hidrógeno.
5. **Etiquetado Zn.** Los sitios Zn válidos se identifican a partir de átomos
   `ZN` y residuos coordinantes; después se proyectan etiquetas sobre la
   superficie.
6. **Precompute de parches.** Cada vértice puede actuar como centro de parche;
   se guardan vecinos ordenados, coordenadas polares locales y tensores `.npy`.
7. **Entrenamiento MIL.** La proteína se trata como un conjunto de parches. El
   modelo aprende una predicción global y, según la arquitectura, una señal
   interpretable a nivel local.
8. **Exportación PLY.** Las predicciones se vuelven a proyectar sobre la malla
   para inspeccionarlas en el visor.

![Proteína a parches](docs/assets/readme/protein_to_patch.png)

## Representación biológica y química

### Etiquetas de zinc

![Creación de ground truth Zn](docs/assets/readme/ground_truth_creation.png)

Una proteína se considera positiva si contiene un sitio Zn estructuralmente
válido. El pipeline no etiqueta cualquier átomo Zn aislado: exige criterios de
coordinación con residuos de la proteína.

| Paso | Criterio |
|---|---|
| Zn candidato | Átomo `ZN` con ocupancia suficiente |
| Coordinación | Residuos de la proteína a distancia compatible con coordinación metálica |
| Sitio válido | Mínimo de residuos coordinantes distintos |
| Proyección | Vértices cercanos al Zn y a los átomos coordinantes se marcan como positivos |
| Agregación a parche | Un parche es positivo si contiene al menos un vértice positivo |

### Features de superficie

| Feature | Qué mide | Por qué importa |
|---|---|---|
| `shape_index` | Forma local de la superficie | Distingue zonas convexas, cóncavas y silla |
| `ddc` | Descriptor geométrico local de curvatura/distancia | Resume contexto de forma alrededor del parche |
| `hbond` | Potencial de puente de hidrógeno | Aproxima compatibilidad polar local |
| `charge` | Carga electrostática proyectada | Los metales y ligandos son sensibles al entorno electrostático |
| `hphob` | Hidrofobicidad | Ayuda a diferenciar cavidades expuestas o apolares |

### Features específicas Zn v2

| Grupo | Campos habituales | Interpretación |
|---|---|---|
| Lewis/CHED | `zn_lewis_strict` | Señal estricta de donadores compatibles con coordinación Zn |
| Densidades atómicas | `zn_N_density`, `zn_O_density`, `zn_S_density` | Densidad local de donadores N, O y S |
| CHED agregado | `zn_ched_density`, `zn_specificity_ratio` | Enriquecimiento de residuos Cys, His, Glu y Asp frente al entorno |
| Compactación | `ca_local_compactness`, `ched_ca_compactness` | Si los residuos cercanos forman un entorno espacialmente compacto |
| Constelación CHED | `ched_constellation_score` | Coherencia geométrica de posibles residuos coordinantes |
| AAIndex | `feat_aaidx_*` | Propiedades de aminoácidos proyectadas sobre superficie, cuando se proporciona fuente AAIndex |

Estas features se guardan en `precompute/_input_feat.npy` junto con sus nombres
en `precompute/_input_feat_names.npy`. Las etiquetas (`zn_label`, `zn_labels`,
`gt`) se usan para entrenamiento/evaluación, no como entrada del modelo.

## Modelos implementados

El repositorio implementa modelos tipo MaSIF sobre parches de superficie y los
integra en un marco de Multiple Instance Learning.

| Componente | Papel |
|---|---|
| Patch encoder | Convierte cada parche geométrico en un embedding |
| Coordenadas locales | Usa vecinos ordenados, radios `rho` y ángulos `theta` |
| Kernels gaussianos | Agregan información local de forma robusta a rotaciones discretas |
| Pooling MIL | Combina parches para predecir la proteína completa |
| Salida por instancia | Permite inspeccionar qué parches sostienen la decisión |
| Vertex pooling | Reproyecta predicciones de parches a vértices de la malla |

### Familias de modelos

| Modelo | Idea |
|---|---|
| `mil_instance` | Baseline MIL con predicción por instancia y agregación global |
| `mils_instance_mlp` | Variante con MLP para enriquecer embeddings antes de clasificar |
| `mils_hybrid_mlp` | Combina señales de instancia y bag |
| `feature_expert` | Arquitectura modular para mezclar features explícitas e interacciones |

![Diagrama Feature Experts](docs/assets/readme/feature_experts_diagram.svg)

### Poolers disponibles

| Pooler | Cuándo es útil |
|---|---|
| `max` | Cuando basta una región muy discriminativa |
| `topk` | Cuando se espera que varias zonas locales apoyen la decisión |
| `lse` | Aproximación suave entre media y máximo |
| `gmean` | Agregación conservadora de evidencias |
| `attention` | Peso aprendido por parche |
| `graph_attention` | Atención con vecindad/relaciones entre parches |

Las suites de experimentos permiten comparar arquitecturas, poolers, features,
normalización, dropout, pérdidas y estrategias de evaluación sin reescribir el
código de entrenamiento.

## Resultados y visualización

Los modelos pueden exportar PLYs con campos escalares por vértice. Esos PLYs se
abren en [`ProteinViewer`](https://github.com/DavidLubianMuniz/ProteinViewer),
un repositorio independiente, para ver la proteína real y cambiar entre ground
truth, features, predicciones y errores.

<p align="center">
  <img src="docs/assets/readme/viewer_1huh_ground_truth.png" width="48%" alt="Ground truth Zn 1HUH">
  <img src="docs/assets/readme/viewer_1huh_prediction_mean.png" width="48%" alt="Predicción media 1HUH">
</p>

<p align="center">
  <img src="docs/assets/readme/viewer_1inn_charge.png" width="48%" alt="Carga en 1INN">
  <img src="docs/assets/readme/viewer_1inn_hphob.png" width="48%" alt="Hidrofobicidad en 1INN">
</p>

En los PLYs exportados aparecen campos como:

| Campo | Significado |
|---|---|
| `gt` | Ground truth por vértice |
| `pred_patch_center` | Predicción en centros de parche |
| `pred_vertex_mean`, `pred_vertex_max`, `pred_vertex_topk` | Predicción reproyectada a vértices con distintas estrategias |
| `pred_bin_*` | Versión binarizada de una predicción |
| `error_*` | Error por vértice frente a `gt` |
| `feat_*` | Feature de entrada exportada para inspección visual |

### Resultados representativos del workspace

Los siguientes valores proceden de CSVs de resultados ya generados en
`TFG/Resultados`. Sirven como referencia rápida de qué se está comparando y del
orden de magnitud observado en validación.

| Suite | Configuración | Bag AUROC | Bag AUPRC | Patch AUROC | Patch AUPRC |
|---|---:|---:|---:|---:|---:|
| Modelos | `mil_instance` + `topk` | 0.836 | 0.838 | 0.799 | 0.071 |
| Modelos | `mils_instance_mlp` + `topk` | 0.824 | 0.806 | 0.815 | 0.086 |
| Modelos | `feature_expert` + `topk` | 0.827 | 0.805 | 0.784 | 0.067 |
| Zn v2 | `base_plus_strict_nos` | 0.909 | 0.907 | 0.913 | 0.192 |
| Zn v2 | `base_plus_all_available_v2` | 0.930 | 0.930 | 0.851 | 0.225 |
| Best try | `feature_expert` + `topk`, dropout 0.075 | 0.915 | 0.913 | 0.911 | 0.242 |

![Comparación de modelos](docs/assets/readme/model_comparison.png)

![Comparación de poolers](docs/assets/readme/pooler_comparison.png)

## Auditoría del dataset

El repositorio incluye auditoría específica para revisar si las clases positiva
y negativa difieren en tamaño, forma, concavidad u otras propiedades intrínsecas
que podrían introducir sesgo.

![Auditoría estructural](docs/assets/readme/dataset_structural_audit.png)

![SMD de features](docs/assets/readme/dataset_feature_smd.png)

La auditoría calcula y compara, entre otras:

| Métrica | Qué ayuda a detectar |
|---|---|
| Número de vértices/caras | Diferencias de tamaño o resolución de malla entre clases |
| Área y volumen aproximados | Proteínas sistemáticamente más grandes o compactas |
| Radios y extensión espacial | Escala geométrica global |
| Curvatura y shape index | Diferencias de forma superficial |
| Concavidad/cavidades | Cavidades profundas que podrían asociarse a sitios funcionales |
| Distribución de `charge`, `hbond`, `hphob` | Sesgos físico-químicos generales |
| SMD | Tamaño de efecto normalizado entre positivos y negativos |

El informe de auditoría se genera en Markdown con tablas y figuras compactas,
por ejemplo bajo `data/audit/<dataset>/audit_report.md`.

## Uso rápido

### Instalación

Desde la raíz de `modern_masif`:

```bash
bash installation/install.sh
```

En cluster, revisa primero los recursos del SLURM correspondiente:

```bash
sbatch installation/install.slurm
```

### Preprocesar una proteína

```bash
python scripts/Precompute/precomputeProtein.py -p 1HUH_A --output-root out/zinc_demo --zn --zn-surface-features-v2
```

### Preprocesar una lista

```bash
python scripts/Precompute/precomputeProtein.py -f data/datasets/Zn/all.txt --output-root out/zinc_mr1p7 --zn --zn-surface-features-v2 --num-workers 8
```

### Ejecutar una suite experimental

```bash
python scripts/Train/experiment.py --config scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml --gpus 0 --dry-run
python scripts/Train/experiment.py --config scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml --gpus 0 --resume
```

`--dry-run` muestra qué se lanzaría sin entrenar. `--resume` continúa una suite
reparando ejecuciones incompletas sin repetir lo que ya está terminado.

### Evaluar y exportar PLYs

```bash
python scripts/evaluate_checkpoint.py --process-suite trained_models/experiment_suites/zn_v2_feature_sets --data_root out/zinc_mr1p7 --dataset val --vertex_pooling --export_plys --gpu 0
```

Si la suite ya fue entrenada y solo faltan los PLYs:

```bash
python scripts/generate_plys.py --suite-dir trained_models/experiment_suites/zn_v2_feature_sets --dataset val --gpu 0
```

### Abrir los resultados en ProteinViewer

El visor vive en un repositorio aparte:

```bash
git clone https://github.com/DavidLubianMuniz/ProteinViewer.git
cd ProteinViewer
python app.py --root /ruta/a/TFG --host 127.0.0.1 --port 8000 --no-build
```

Después abre `http://localhost:8000` y carga PLYs como
`Resultados/ply_exports_best_Try_val/vertex_pooling/per_protein_vertex_ply/1HUH_A_pred_multi_pooling.ply`.

## Rutas útiles

| Necesidad | Dónde mirar |
|---|---|
| Preprocesado completo | [`scripts/Precompute/README.md`](scripts/Precompute/README.md) |
| Sistema de experimentos | [`scripts/Train/experiments/README.md`](scripts/Train/experiments/README.md) |
| Modelos | [`src/core/models/README.md`](src/core/models/README.md) |
| Poolers MIL | [`src/core/poolers/README.md`](src/core/poolers/README.md) |
| Dataset y dataloaders | [`src/core/data/README.md`](src/core/data/README.md) |
| Auditoría de sesgos | [`docs/dataset_audit.es.md`](docs/dataset_audit.es.md) |
| Visualización de resultados | [`scripts/generate_plys.py`](scripts/generate_plys.py) y [`ProteinViewer`](https://github.com/DavidLubianMuniz/ProteinViewer) |

## Nota de alcance

Este proyecto es una herramienta de investigación y análisis computacional. Sus
salidas no deben interpretarse como predicciones clínicas ni como sustituto de
validación experimental. La reproducibilidad depende de las versiones de PDB,
MSMS, APBS, PyMeshLab, CUDA/PyTorch y de las rutas de datos usadas en cada
entorno.
