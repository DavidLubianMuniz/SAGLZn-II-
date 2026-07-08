# Auditoría del Dataset (`audit_preprocessed_dataset.py`)

## ¿Por qué auditar el dataset?

Antes de entrenar un modelo para predecir sitios de unión a Zn en superficies proteicas, es esencial entender la composición del dataset y sus posibles sesgos. Un modelo puede aprender a explotar correlaciones espurias — como el tamaño de la proteína o la concavidad de la superficie — en lugar de patrones genuinos de unión a Zn.

Esta herramienta de auditoría genera métricas completas por proteína, comparaciones estadísticas entre proteínas positivas y negativas, y visualizaciones para ayudarte a responder preguntas como:

- ¿Son las proteínas positivas sistemáticamente más grandes o más cóncavas que las negativas?
- ¿Qué fracción de los parches están etiquetados como positivos en proteínas de unión a Zn?
- ¿Difieren las distribuciones de features entre proteínas positivas y negativas?
- ¿Hay outliers que puedan distorsionar el entrenamiento?

## Inicio rápido

```bash
python scripts/Analysis/audit_preprocessed_dataset.py \
  --preprocessed-root /ruta/a/root/preprocesada \
  --output-dir /ruta/a/salida/auditoria \
  --positive-list data/Zn/positives.txt \
  --negative-list data/Zn/negatives.txt \
  --train-list data/Zn/train.txt \
  --val-list data/Zn/val.txt \
  --test-list data/Zn/test.txt
```

## Formato de entrada

La raíz preprocesada debe contener un subdirectorio por proteína. Se soportan dos formatos:

### Formato legacy (modern_masif)

```
root_preprocesada/
  1ABC_A/
    precompute/
      _input_feat.npy
      _mask.npy
      _zn_labels.npy
      _list_indices.npy
      ...
```

### Formato estilo NNAF

```
root_preprocesada/
  1ABC_A/
    features/
      feature_matrix.npy
      charge.npy
      ...
    patches/
      patch_indices.npy
      patch_mask.npy
      patch_labels.npz
    zinc/
      vertex_label_hard.npy
    surface/
      vertices.npy
      faces.npy
      normals.npy
    metadata.json
```

## Archivos de salida

| Archivo | Descripción |
|---|---|
| `protein_metrics.csv` | Una fila por proteína con todas las métricas calculadas |
| `group_summary.csv` | Resúmenes estadísticos agrupados por etiqueta, split y split+etiqueta |
| `bias_comparison.csv` | Comparación positivo vs negativo con SMD, d de Cohen, delta de Cliff |
| `strata_assignments.csv` | Asignación de estratos por proteína (para evaluación estratificada) |
| `audit_report.md` | Informe didáctico con figuras incrustadas e interpretación |
| `figures/*.svg` | Figuras SVG para cada familia de métricas |
| `figures/correlation_heatmap_model_inputs.svg` | Correlaciones de Pearson entre las medias por proteína de todos los canales que entran al modelo |

El mapa `correlation_heatmap_model_inputs.svg` se limita a las características
presentes en la matriz de entrada. Incluye los canales base de MaSIF y cualquier
canal adicional disponible, como Lewis, CHED, AAindex o compacidad. No incorpora
la etiqueta, el tamaño de la proteína, la geometría global ni métricas derivadas
de la evaluación.

## Métricas clave explicadas

### Fracción de parches positivos (positive_patch_fraction)

La **positive_patch_fraction** mide qué fracción de los parches de la superficie de una proteína están etiquetados como sitios de unión a Zn. En proteínas negativas este valor es 0 por definición. En proteínas positivas, un valor muy bajo (p.ej., < 0.02) significa que el sitio de unión es pequeño en relación a toda la superficie, lo que puede dificultar la detección.

### Concavidad

La concavidad mide cuánto se curva la superficie hacia dentro. Valores positivos indican cavidades/bolsillos. El Zn suele unirse en cavidades, por lo que es esperable cierta correlación entre concavidad y presencia de Zn. Sin embargo, si la diferencia de concavidad entre positivas y negativas es demasiado grande (SMD > 0.5), el modelo podría estar aprendiendo simplemente a detectar cavidades en lugar de patrones específicos de Zn.

### SMD (Diferencia de Medias Estandarizada)

El SMD cuantifica la diferencia de medias entre dos grupos (positivo vs negativo) en relación a su desviación estándar combinada:

```
SMD = (media_pos - media_neg) / sqrt((std_pos² + std_neg²) / 2)
```

Interpretación:
- \|SMD\| < 0.1: ideal (sin diferencia significativa)
- 0.1 ≤ \|SMD\| < 0.2: aceptable
- 0.2 ≤ \|SMD\| < 0.5: aviso (diferencia notable)
- \|SMD\| ≥ 0.5: problemático (diferencia grande)

## Opciones de CLI

| Opción | Descripción |
|---|---|
| `--preprocessed-root` | Directorio raíz con subdirectorios por proteína |
| `--output-dir` | Dónde escribir los resultados de la auditoría |
| `--positive-list` | Archivo de texto con IDs de proteínas positivas |
| `--negative-list` | Archivo de texto con IDs de proteínas negativas |
| `--train-list` | Archivo de texto con IDs de entrenamiento |
| `--val-list` | Archivo de texto con IDs de validación |
| `--test-list` | Archivo de texto con IDs de test |
| `--high-concavity-mode` | `fixed` (umbral fijo) o `percentile` |
| `--high-concavity-threshold` | Umbral fijo para concavidad alta (defecto: 0.25) |
| `--high-concavity-percentile` | Percentil para concavidad alta (defecto: 90) |
| `--max-feature-values-per-protein` | Máx. valores de feature a muestrear por proteína (defecto: 5000) |
| `--concavity-stratify-mode` | `quantile` o `fixed` para estratos |
| `--skip-figures` | Omitir generación de figuras SVG |
| `--quiet` | Reducir verbosidad |

## Uso con evaluación estratificada

La auditoría genera `strata_assignments.csv` que se puede pasar a la evaluación:

```bash
python scripts/evaluate_checkpoint.py \
  --run_dir trained_models/experimento_x/run_1 \
  --strata-file audit_output/strata_assignments.csv
```

O en configuraciones YAML de experimentos:

```yaml
evaluation:
  strata_file: "audit_output/strata_assignments.csv"
  stratified_metrics: true
```
