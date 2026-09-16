# SAGLZn-II

**Sistema de Aprendizaje Geométrico para la Localización de sitios Zn(II) en proteínas**

Trabajo de Fin de Grado centrado en el uso de **aprendizaje profundo geométrico sobre superficies proteicas** para estudiar, detectar y localizar regiones compatibles con sitios de unión a Zn(II).

El proyecto parte del enfoque de **MaSIF (Molecular Surface Interaction Fingerprinting)** y lo adapta a un caso de estudio específico: representar proteínas como superficies moleculares, calcular descriptores geométricos y físico-químicos por vértice, construir parches locales, entrenar modelos sobre esas representaciones y proyectar las predicciones de nuevo sobre la superficie 3D.

> **Repositorio complementario:** [ProteinViewer](https://github.com/DavidLubianMuniz/ProteinViewer), desarrollado para visualizar superficies, propiedades moleculares, ground truth, predicciones, errores y resultados experimentales generados por este proyecto.

> **Criterio de esta revisión:** se conserva el contenido técnico y visual del README original; los cambios son correcciones de nomenclatura, aclaraciones sobre el TFG y ampliaciones de contexto.

![Predicción de sitio Zn sobre superficie 1HUH](docs/assets/readme/viewer_1huh_prediction_mean.png)

## Resumen

| Área | Implementado |
|---|---|
| Datos estructurales | Descarga de PDB, selección por cadena, preparación estructural y particiones train/validation/test |
| Superficie molecular | Mallas PLY generadas con MSMS, regularización con PyMeshLab y propiedades por vértice |
| Aprendizaje geométrico | Representación por parches de superficie, modelos tipo MaSIF, PyTorch y PyTorch Lightning |
| Aprendizaje débil | Multiple Instance Learning (MIL) a nivel de proteína con señal interpretable por parche |
| Química de Zn(II) | Etiquetado de sitios Zn y descriptores CHED, densidades N/O/S, compactación, especificidad y AAIndex opcional |
| Experimentación | Suites reproducibles para comparar arquitecturas, features, poolers, pérdidas y configuraciones |
| Evaluación | Métricas por proteína, parche y vértice, estudios de ablación y reproyección a superficie |
| Auditoría | Análisis de tamaño, forma, concavidad y distribuciones físico-químicas para detectar sesgos del dataset |
| Visualización | Exportación PLY e integración con ProteinViewer |

## Índice

- [Objetivo del TFG](#objetivo-del-tfg)
- [Relación con MaSIF, `modern_masif` y ProteinViewer](#relación-con-masif-modern_masif-y-proteinviewer)
- [Pipeline completo](#pipeline-completo)
- [Representación biológica y química](#representación-biológica-y-química)
- [Modelos y aprendizaje](#modelos-y-aprendizaje)
- [Resultados y visualización](#resultados-y-visualización)
- [Experimentación y evaluación](#experimentación-y-evaluación)
- [Resultados representativos](#resultados-representativos)
- [Auditoría del dataset](#auditoría-del-dataset)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Instalación](#instalación)
- [Uso rápido](#uso-rápido)
- [Visualización con ProteinViewer](#visualización-con-proteinviewer)
- [Documentación adicional](#documentación-adicional)
- [Alcance y limitaciones](#alcance-y-limitaciones)

## Objetivo del TFG

El problema se formula sobre la **superficie tridimensional de una proteína**, no únicamente sobre su secuencia.

Cada cadena proteica se transforma en una malla triangular sobre la que se proyectan propiedades geométricas, físico-químicas y descriptores relacionados con la coordinación de Zn(II). A partir de esa superficie se construyen vecindarios locales o **parches**, que sirven como entrada a modelos de aprendizaje geométrico.

En términos prácticos:

| Concepto | Representación utilizada |
|---|---|
| Proteína | Una cadena PDB, por ejemplo `1HUH_A` |
| Superficie | Malla triangular con vértices, caras y propiedades escalares |
| Vértice | Punto de la superficie con información geométrica y físico-química |
| Parche | Vecindario local de superficie centrado en un vértice |
| Etiqueta Zn | Señal asociada a regiones próximas a un sitio Zn estructuralmente válido |
| Bag MIL | Conjunto de parches pertenecientes a una proteína |
| Predicción global | Probabilidad asociada a la proteína |
| Predicción local | Señal por parche y/o por vértice que puede reproyectarse sobre la superficie |

Aunque el caso de estudio es biomolecular, el núcleo del trabajo es de **Ingeniería Informática**: procesamiento reproducible de datos, diseño de representaciones, aprendizaje profundo geométrico, experimentación, evaluación, análisis de sesgos e interpretabilidad visual.

## Relación con MaSIF, `modern_masif` y ProteinViewer

### MaSIF

El proyecto toma como referencia **MaSIF**, un enfoque de aprendizaje geométrico diseñado para trabajar sobre superficies moleculares mediante parches locales.

Este repositorio no pretende presentar MaSIF como trabajo original propio. Utiliza y adapta ideas y componentes del pipeline de MaSIF para el problema concreto estudiado en el TFG.

### Nombre histórico `modern_masif`

Durante el desarrollo aparecen todavía identificadores internos como:

- el nombre de paquete `modern-masif`;
- el entorno Conda `modern_masif`;
- rutas o comentarios históricos que contienen `modern_masif`.

Esos nombres se conservan en partes del código por compatibilidad e historia del desarrollo, pero **el proyecto consolidado del TFG es SAGLZn-II**.

Cuando la documentación hable del repositorio del TFG debe enlazar a:

```text
https://github.com/DavidLubianMuniz/SAGLZn-II-
```

y no al antiguo repositorio `modern_masif`.

### ProteinViewer

[ProteinViewer](https://github.com/DavidLubianMuniz/ProteinViewer) es una aplicación independiente desarrollada como herramienta complementaria del TFG.

Permite inspeccionar:

- mallas PLY;
- propiedades geométricas y físico-químicas;
- features específicas de Zn;
- ground truth;
- predicciones y errores;
- resultados de experimentos;
- parches y embeddings;
- estructura molecular 3D.

La separación en dos repositorios mantiene desacoplados el pipeline de aprendizaje y la herramienta de visualización.

## Pipeline completo

![Resumen del método MaSIF](docs/assets/readme/masif_method.png)

El flujo de trabajo separa preparación de datos, representación geométrica, entrenamiento, evaluación y visualización.

1. **Selección de proteínas.**  
   Se parte de listas de cadenas PDB positivas y negativas, por ejemplo en `data/datasets/Zn`.

2. **Descarga y preparación estructural.**  
   Se descarga la estructura, se extrae la cadena objetivo y se prepara una versión compatible con el pipeline.

3. **Generación de superficie molecular.**  
   MSMS genera una malla triangular de la superficie accesible al solvente; PyMeshLab ayuda a regularizar la malla.

4. **Cálculo de propiedades por vértice.**  
   Sobre la superficie se proyectan descriptores geométricos y físico-químicos como curvatura, carga, hidrofobicidad y potencial de puente de hidrógeno.

5. **Identificación y etiquetado de sitios Zn.**  
   Se analizan átomos `ZN`, residuos coordinantes y criterios geométricos para construir el ground truth.

6. **Cálculo de features específicas de Zn.**  
   Se incorporan señales relacionadas con donadores, composición CHED, densidades de N/O/S, compactación local, especificidad y, opcionalmente, propiedades AAIndex.

7. **Precompute de parches.**  
   Cada vértice puede actuar como centro de un parche. Se almacenan vecinos ordenados, coordenadas polares locales y tensores de entrada.

8. **Entrenamiento.**  
   Los parches se procesan con modelos geométricos y se integran mediante Multiple Instance Learning para obtener predicciones globales y señales locales.

9. **Evaluación.**  
   Se calculan métricas a nivel de proteína, parche y vértice, además de estudios de ablación y comparaciones entre configuraciones.

10. **Reproyección y visualización.**  
    Las predicciones se proyectan de nuevo sobre la superficie y se exportan a PLY para analizarlas en ProteinViewer.

![Proteína a parches](docs/assets/readme/protein_to_patch.png)

## Representación biológica y química

### Etiquetas de Zn(II)

![Creación de ground truth Zn](docs/assets/readme/ground_truth_creation.png)

El pipeline no considera automáticamente válido cualquier átomo de Zn aislado. El etiquetado utiliza información estructural y de coordinación.

| Paso | Criterio |
|---|---|
| Zn candidato | Átomo `ZN` con ocupancia suficiente |
| Coordinación | Residuos de la proteína a distancia compatible con coordinación metálica |
| Sitio válido | Número mínimo de residuos coordinantes distintos |
| Proyección | Vértices próximos al Zn y/o a los átomos coordinantes se marcan como positivos |
| Agregación a parche | Un parche es positivo si contiene al menos un vértice positivo |

### Features de superficie

| Feature | Qué mide | Por qué importa |
|---|---|---|
| `shape_index` | Forma local de la superficie | Distingue zonas convexas, cóncavas y silla |
| `ddc` | Descriptor geométrico local de curvatura/distancia | Resume contexto de forma alrededor del parche |
| `hbond` | Potencial de puente de hidrógeno | Aproxima compatibilidad polar local |
| `charge` | Carga electrostática proyectada | Los metales y ligandos son sensibles al entorno electrostático |
| `hphob` | Hidrofobicidad | Ayuda a diferenciar cavidades expuestas o apolares |

### Features específicas de Zn v2

| Grupo | Campos habituales | Interpretación |
|---|---|---|
| Lewis / CHED | `zn_lewis_strict` | Señal de donadores compatibles con coordinación de Zn |
| Densidades atómicas | `zn_N_density`, `zn_O_density`, `zn_S_density` | Densidad local de posibles átomos donadores |
| CHED agregado | `zn_ched_density`, `zn_specificity_ratio` | Enriquecimiento de Cys, His, Glu y Asp respecto al entorno |
| Compactación | `ca_local_compactness`, `ched_ca_compactness` | Organización espacial local |
| Constelación CHED | `ched_constellation_score` | Coherencia geométrica de posibles residuos coordinantes |
| AAIndex | `feat_aaidx_*` | Propiedades de aminoácidos proyectadas sobre la superficie |

Las features se guardan en los precomputes junto con sus nombres. Las etiquetas (`zn_label`, `zn_labels`, `gt`) se utilizan como referencia para entrenamiento y evaluación y no deben confundirse con features de entrada.

## Modelos y aprendizaje

El repositorio integra modelos tipo MaSIF sobre parches con un marco de **Multiple Instance Learning**.

| Componente | Función |
|---|---|
| Patch encoder | Convierte un parche geométrico en una representación latente |
| Coordenadas locales | Describe vecinos mediante radios `rho` y ángulos `theta` |
| Kernels gaussianos | Agregan información local de forma robusta a rotaciones discretas |
| Clasificación por instancia | Produce evidencia a nivel de parche |
| Pooling MIL | Agrega múltiples parches para predecir la proteína |
| Vertex pooling | Reproyecta predicciones de parches a vértices de la malla |

### Familias de modelos incluidas

| Modelo | Idea principal |
|---|---|
| `mil_instance` | Baseline MIL con predicción por instancia y agregación global |
| `mils_instance_mlp` | Enriquece embeddings mediante MLP antes de clasificar |
| `mils_hybrid_mlp` | Combina señales de instancia y de bag |
| `feature_expert` | Arquitectura modular para mezclar grupos de features e interacciones |

![Diagrama Feature Experts](docs/assets/readme/feature_experts_diagram.svg)

### Poolers

| Pooler | Uso |
|---|---|
| `max` | Conserva la región con mayor evidencia |
| `topk` | Agrega varias regiones locales relevantes |
| `lse` | Aproximación suave entre media y máximo |
| `gmean` | Agregación conservadora de evidencias |
| `attention` | Aprende un peso por parche |
| `graph_attention` | Utiliza relaciones o vecindad entre parches |

## Resultados y visualización

Los modelos pueden exportar PLYs con campos escalares por vértice. Esos PLYs se
abren en [ProteinViewer](https://github.com/DavidLubianMuniz/ProteinViewer), un
repositorio independiente desarrollado como herramienta complementaria del TFG,
para ver la proteína real y cambiar entre ground truth, features, predicciones
y errores.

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

## Experimentación y evaluación

Las suites experimentales permiten comparar configuraciones sin reescribir el código de entrenamiento.

Se pueden estudiar, entre otros:

- familias de modelos;
- grupos de features;
- poolers MIL;
- vertex pooling;
- normalización;
- dropout;
- pérdidas;
- hiperparámetros;
- semillas;
- estrategias de evaluación.

Las salidas permiten analizar resultados a distintos niveles:

- **proteína / bag**;
- **parche**;
- **vértice**;
- **por proteína individual**;
- **por configuración o suite**.

## Resultados representativos

Los siguientes valores proceden de CSVs de resultados ya generados durante el TFG
(originalmente almacenados en `TFG/Resultados`). Sirven como referencia rápida de
qué se está comparando y del orden de magnitud observado en validación.

Deben interpretarse como resultados de las particiones y configuraciones concretas
utilizadas, no como una afirmación general sobre capacidad de generalización.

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

Las figuras incluidas en el repositorio permiten conservar una evidencia visual de los experimentos. Si se desea publicar también los CSV completos de los resultados, es preferible incorporarlos a una ruta estable del propio repositorio, por ejemplo `docs/results/`, en lugar de referenciar una ruta local del workspace como `TFG/Resultados`.

## Auditoría del dataset

El repositorio incluye herramientas para comprobar si las clases positiva y negativa presentan diferencias sistemáticas que puedan convertirse en atajos espurios para el modelo.

![Auditoría estructural](docs/assets/readme/dataset_structural_audit.png)

![SMD de features](docs/assets/readme/dataset_feature_smd.png)

Entre las magnitudes analizadas se incluyen:

| Métrica | Qué ayuda a detectar |
|---|---|
| Número de vértices/caras | Diferencias de tamaño o resolución de malla entre clases |
| Área y volumen aproximados | Proteínas sistemáticamente más grandes o compactas |
| Radios y extensión espacial | Escala geométrica global |
| Curvatura y shape index | Diferencias de forma superficial |
| Concavidad/cavidades | Cavidades profundas que podrían asociarse a sitios funcionales |
| Distribución de `charge`, `hbond`, `hphob` | Sesgos físico-químicos generales |
| SMD | Tamaño de efecto normalizado entre positivos y negativos |

El informe de auditoría puede generarse en Markdown, por ejemplo bajo:

```text
data/audit/<dataset>/audit_report.md
```

## Estructura del repositorio

| Ruta | Contenido |
|---|---|
| [`src/core`](src/core) | Código principal de modelos, datasets, entrenamiento, evaluación, poolers y experimentación |
| [`src/masif`](src/masif) | Pipeline MaSIF adaptado: PDB, triangulación, features de superficie y precompute |
| [`src/masif_site`](src/masif_site) | Componentes relacionados con la formulación MaSIF-site |
| [`scripts/Precompute`](scripts/Precompute) | Entrada unificada para generar superficies, features, etiquetas Zn y parches |
| [`scripts/Train`](scripts/Train) | Entrenamiento directo y suites experimentales reproducibles |
| [`scripts/Analysis`](scripts/Analysis) | Auditoría de datasets preprocesados, métricas de tamaño/forma y sesgos |
| [`scripts/generate_plys.py`](scripts/generate_plys.py) | Exportación de PLYs con predicciones por vértice desde checkpoints existentes |
| [`scripts/evaluate_checkpoint.py`](scripts/evaluate_checkpoint.py) | Evaluación de checkpoints y exportación de resultados |
| [`scripts/visualize_protein.py`](scripts/visualize_protein.py) | Preparación de proteínas para visualización |
| [`data/datasets`](data/datasets) | Listas `train`, `val`, `test`, positivas y negativas |
| [`docs`](docs) | Documentación técnica, figuras y análisis |
| [`installation`](installation) | Instalación local o en cluster |
| [`external_software`](external_software) | Software externo utilizado por el pipeline |

## Instalación

### Clonar el repositorio

```bash
git clone https://github.com/DavidLubianMuniz/SAGLZn-II-.git
cd SAGLZn-II-
```

### Instalación automatizada

```bash
bash installation/install.sh
```

En entornos gestionados mediante SLURM:

```bash
sbatch installation/install.slurm
```

> **Nota sobre nombres históricos:** algunos scripts de instalación todavía utilizan `modern_masif` como nombre de entorno o ruta histórica. Si se cambia el nombre físico del checkout, deben revisarse esas rutas o conservarse mediante configuración explícita.

## Uso rápido

### Preprocesar una proteína

```bash
python scripts/Precompute/precomputeProtein.py \
  -p 1HUH_A \
  --output-root out/zinc_demo \
  --zn \
  --zn-surface-features-v2
```

### Preprocesar una lista

```bash
python scripts/Precompute/precomputeProtein.py \
  -f data/datasets/Zn/all.txt \
  --output-root out/zinc_mr1p7 \
  --zn \
  --zn-surface-features-v2 \
  --num-workers 8
```

### Ejecutar una suite experimental

```bash
python scripts/Train/experiment.py \
  --config scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml \
  --gpus 0 \
  --dry-run

python scripts/Train/experiment.py \
  --config scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml \
  --gpus 0 \
  --resume
```

`--dry-run` permite comprobar qué ejecuciones se lanzarían sin iniciar el entrenamiento. `--resume` continúa una suite y evita repetir ejecuciones que ya estén completas.

### Evaluar un checkpoint y exportar PLYs

```bash
python scripts/evaluate_checkpoint.py \
  --process-suite trained_models/experiment_suites/zn_v2_feature_sets \
  --data_root out/zinc_mr1p7 \
  --dataset val \
  --vertex_pooling \
  --export_plys \
  --gpu 0
```

Si los modelos ya están entrenados y solo faltan las superficies de salida:

```bash
python scripts/generate_plys.py \
  --suite-dir trained_models/experiment_suites/zn_v2_feature_sets \
  --dataset val \
  --gpu 0
```

## Visualización con ProteinViewer

Clona [ProteinViewer](https://github.com/DavidLubianMuniz/ProteinViewer):

```bash
git clone https://github.com/DavidLubianMuniz/ProteinViewer.git
cd ProteinViewer
```

Instala sus dependencias y arráncalo indicando como `--root` una carpeta que contenga los resultados del TFG:

```bash
python app.py --root /ruta/a/resultados --host 127.0.0.1 --port 8000 --no-build
```

ProteinViewer permite cambiar entre ground truth, predicciones, errores y features,
comparar campos con cámara sincronizada y explorar la estructura molecular asociada.

Por ejemplo, una exportación del workspace original podía encontrarse en una ruta como:

```text
Resultados/ply_exports_best_Try_val/vertex_pooling/per_protein_vertex_ply/1HUH_A_pred_multi_pooling.ply
```

La ruta concreta depende de dónde se hayan guardado los resultados del experimento.

## Documentación adicional

| Necesidad | Documento |
|---|---|
| Preprocesado completo | [`scripts/Precompute/README.md`](scripts/Precompute/README.md) |
| Sistema de experimentos | [`scripts/Train/experiments/README.md`](scripts/Train/experiments/README.md) |
| Modelos | [`src/core/models/README.md`](src/core/models/README.md) |
| Poolers MIL | [`src/core/poolers/README.md`](src/core/poolers/README.md) |
| Dataset y dataloaders | [`src/core/data/README.md`](src/core/data/README.md) |
| Auditoría de sesgos | [`docs/dataset_audit.es.md`](docs/dataset_audit.es.md) |
| Modelos y arquitectura | [`docs/models.es.md`](docs/models.es.md) |
| Entrenamiento | [`docs/training.es.md`](docs/training.es.md) |
| Exportación PLY | [`scripts/generate_plys.py`](scripts/generate_plys.py) |
| Visualización | [ProteinViewer](https://github.com/DavidLubianMuniz/ProteinViewer) |

## Alcance y limitaciones

- Es un proyecto de investigación y un Trabajo de Fin de Grado.
- Los resultados dependen de los datasets, particiones, criterios de etiquetado y configuraciones experimentales utilizados.
- El procesamiento completo depende de herramientas externas como MSMS, APBS, PyMeshLab y del entorno de PyTorch/CUDA.
- Las predicciones son resultados de análisis computacional y no deben interpretarse como conclusiones clínicas ni como sustituto de validación experimental.
- Parte del código conserva nombres históricos asociados a `modern_masif`; esos nombres no implican que exista otro repositorio principal del TFG.
- Si el proyecto se distribuye públicamente como software reutilizable, conviene documentar explícitamente las licencias y atribuciones de MaSIF y de las dependencias redistribuidas.
