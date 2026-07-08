# Evaluación Estratificada

## Motivación

Al evaluar un modelo de predicción de sitios de unión a Zn, las métricas globales como AUROC o AUPRC pueden ocultar variaciones importantes de rendimiento entre distintos tipos de proteínas. Un modelo puede lograr buenas métricas globales rindiendo muy bien en casos "fáciles" (cavidades profundas) mientras falla en los más difíciles (superficies planas con sitios de unión pequeños).

La evaluación estratificada desglosa las métricas de rendimiento por características de la proteína — concavidad, extensión del sitio de unión, tamaño — para revelar dónde acierta el modelo y dónde tiene dificultades.

## Preguntas clave que responde

- ¿El modelo funciona peor en proteínas positivas planas (baja concavidad)?
- ¿El modelo depende de la concavidad para detectar Zn?
- ¿El recall cae cuando el sitio de unión es muy pequeño?
- ¿El tamaño de la proteína afecta a la tasa de falsos positivos?

## Flujo de trabajo

### 1. Generar asignaciones de estratos

Primero, ejecuta la auditoría para generar `strata_assignments.csv`:

```bash
python scripts/Analysis/audit_preprocessed_dataset.py \
  --preprocessed-root /ruta/a/root/preprocesada \
  --output-dir audit_output \
  --positive-list data/Zn/positives.txt \
  --negative-list data/Zn/negatives.txt \
  --train-list data/Zn/train.txt \
  --val-list data/Zn/val.txt \
  --test-list data/Zn/test.txt
```

Esto produce `audit_output/strata_assignments.csv` con las columnas:

| Columna | Descripción |
|---|---|
| `protein_id` | Identificador de la proteína |
| `label` | positive / negative |
| `split` | train / val / test |
| `mean_concavity` | Concavidad media por vértice |
| `positive_patch_fraction` | Fracción de parches etiquetados como positivos |
| `n_vertices` | Número de vértices de la superficie |
| `stratum_concavity` | flat_positive / medium_concavity_positive / high_concavity_positive / negative |
| `stratum_positive_extent` | small_site / medium_site / large_site / no_site |
| `stratum_size` | small_protein / medium_protein / large_protein |
| `stratum_combined` | Estrato combinado (ej., `flat_positive_small_site_medium_protein`) |

### 2. Evaluar con estratos

Pasa el archivo de estratos al script de evaluación:

```bash
python scripts/evaluate_checkpoint.py \
  --run_dir trained_models/experimento_x/run_1 \
  --data_root /ruta/a/root/preprocesada \
  --split val \
  --strata-file audit_output/strata_assignments.csv
```

Esto añade `stratified_metrics.csv`, `stratified_metrics.json` y `stratified_report.md` al directorio de salida de la evaluación.

### 3. Usar en configuraciones YAML de experimentos

Añade a tu YAML de experimento:

```yaml
evaluation:
  strata_file: "audit_output/strata_assignments.csv"
  stratified_metrics: true
  stratify_by:
    - concavity
    - positive_extent
    - size
```

Después de cada entrenamiento, la evaluación post-entrenamiento calculará automáticamente las métricas estratificadas.

## Definición de estratos

### Estratos de concavidad (para proteínas positivas)

- **flat_positive**: Tercil más bajo de concavidad media entre las proteínas positivas. Superficies relativamente planas.
- **medium_concavity_positive**: Tercil medio.
- **high_concavity_positive**: Tercil más alto. Proteínas con cavidades profundas.
- **negative**: Todas las proteínas negativas (sin sitio de Zn).

### Estratos de extensión del sitio

- **small_site**: Tercil más bajo de `positive_patch_fraction`. El sitio de unión cubre una fracción pequeña de la superficie.
- **medium_site**: Tercil medio.
- **large_site**: Tercil más alto. El sitio de unión es grande en relación a la superficie.
- **no_site**: Proteínas negativas.

### Estratos de tamaño

- **small_protein**: Tercil más bajo de `n_vertices`. Proteínas pequeñas.
- **medium_protein**: Tercil medio.
- **large_protein**: Tercil más alto. Proteínas grandes con muchas caras en la malla.

## Métricas calculadas por estrato

### A nivel de proteína (bag)

- AUROC, AUPRC
- Accuracy, balanced accuracy, recall, precision, specificity, F1 (umbral 0.5)
- n_proteins, n_positive, n_negative

### A nivel de parche

- AUROC, AUPRC
- Recall, precision, F1
- n_patches, n_positive_patches

### Métricas de ranking (solo para positivos)

Para estratos que contienen proteínas positivas:

- **top1_hit_rate**: Fracción de proteínas positivas donde el parche con mayor puntuación es positivo.
- **top5_hit_rate**: Fracción donde al menos uno de los 5 mejores parches es positivo.
- **mean_score_gap**: Diferencia media entre la puntuación máxima en parches positivos y la máxima en negativos.

## Interpretación de resultados

### Estratos de concavidad

Si el AUROC/AUPRC es mucho más alto en `high_concavity_positive` que en `flat_positive`, el modelo puede estar apoyándose en la geometría de cavidad en lugar de patrones específicos de Zn. Considera:

- Entrenar con muestreo de negativos consciente de la concavidad
- Añadir proteínas positivas de superficie plana al conjunto de entrenamiento
- Usar evaluación estratificada para monitorizar esta brecha

### Estratos de extensión del sitio

Si el recall cae drásticamente para proteínas `small_site`, el modelo tiene dificultades con sitios de unión pequeños. Esto es esperable hasta cierto punto — los sitios más pequeños son más difíciles de detectar — pero una brecha grande sugiere que el modelo podría beneficiarse de:

- Minería de negativos difíciles enfocada en proteínas de sitio pequeño
- Ajustar el umbral de parche positivo durante el entrenamiento
- Estrategias de parches multi-escala

### Estratos de tamaño

Si la tasa de falsos positivos aumenta con el tamaño de la proteína, el modelo produce más falsas alarmas en proteínas grandes (más parches → más oportunidades de falsos positivos). Mitigaciones:

- Pooling o normalización consciente del tamaño
- Calibración de umbral por proteína

## Archivos generados

| Archivo | Descripción |
|---|---|
| `stratified_metrics.csv` | Métricas por estrato |
| `stratified_metrics.json` | Mismos datos en formato JSON |
| `stratified_report.md` | Informe con guía de interpretación |
