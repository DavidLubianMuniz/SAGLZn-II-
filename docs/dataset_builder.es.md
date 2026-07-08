# Constructor de Datasets Zn de NNAF - Documentación Oficial

## Índice

1. [Visión general](#1-visión-general)
2. [Por qué se separa la construcción del dataset del preprocesado](#2-por-qué-se-separa-la-construcción-del-dataset-del-preprocesado)
3. [Problema biológico: proteínas de unión a Zn](#3-problema-biológico-proteínas-de-unión-a-zn)
4. [Qué es una proteína positiva](#4-qué-es-una-proteína-positiva)
5. [Qué es una proteína negativa limpia](#5-qué-es-una-proteína-negativa-limpia)
6. [Búsqueda de candidatos](#6-búsqueda-de-candidatos)
7. [Procesamiento temporal de candidatos](#7-procesamiento-temporal-de-candidatos)
8. [Métricas extraídas por candidato](#8-métricas-extraídas-por-candidato)
9. [Métricas pre-label vs derivadas de la etiqueta](#9-métricas-pre-label-vs-derivadas-de-la-etiqueta)
10. [Estrategia de mitigación de sesgos](#10-estrategia-de-mitigación-de-sesgos)
11. [Fórmulas de sesgo](#11-fórmulas-de-sesgo)
12. [Construcción de splits](#12-construcción-de-splits)
13. [Estrategia de reemplazo / selección greedy](#13-estrategia-de-reemplazo--selección-greedy)
14. [Estrategia de uso de disco](#14-estrategia-de-uso-de-disco)
15. [Ejecución en paralelo](#15-ejecución-en-paralelo)
16. [Archivos de salida](#16-archivos-de-salida)
17. [Informes y gráficas](#17-informes-y-gráficas)
18. [Cómo ejecutar](#18-cómo-ejecutar)
19. [Cómo interpretar la salida](#19-cómo-interpretar-la-salida)
20. [Cómo ejecutar el preprocesado final después](#20-cómo-ejecutar-el-preprocesado-final-después)
21. [Limitaciones](#21-limitaciones)
22. [Resolución de problemas](#22-resolución-de-problemas)

---

## 1. Visión general

El Constructor de Datasets Zn de NNAF es la **única herramienta oficial** para
construir datasets balanceados de proteínas Zn-positivas/Zn-negativas para
aprendizaje automático sobre superficies moleculares. Sustituye el flujo
de preprocesar todo y seleccionar después por un enfoque
**streaming iterativo**:

1. **Consultar** IDs de proteínas candidatas desde RCSB PDB o listas del
   usuario.
2. **Evaluar** cada candidato temporalmente: descargar el PDB, opcionalmente
   generar una superficie molecular temporal, extraer ~50 métricas numéricas
   ligeras y **eliminar todos los archivos temporales pesados**.
3. **Filtrar** candidatos por validez química, tiers de calidad y filtros de
   texto sobre anotaciones de unión a metales.
4. **Seleccionar** un conjunto balanceado train/val/test usando estrategias
   configurables. Hay tres estrategias disponibles:
   - **nearest-neighbor** (vecino más cercano): cada proteína positiva se
     empareja con la negativa más parecida (según distancia numérica en las
     variables de balance); los pares van juntos al mismo split.
   - **greedy** (codicioso): se barajan los candidatos aleatoriamente y se
     toman los primeros N de cada clase; opcionalmente, candidatos posteriores
     pueden reemplazar a los anteriores si mejoran el balance global.
   - **matched pairs** (pares emparejados): positivos y negativos se agrupan
     por categorías gruesas de tamaño y número de cadenas, y se emparejan
     dentro de cada grupo.
   Estas estrategias se explican en detalle en la [Sección 10](#10-estrategia-de-mitigación-de-sesgos).
5. **Auditar** sesgos mediante Standardized Mean Differences (SMD) y un
   BiasScore compuesto. Reemplazar candidatos mal emparejados cuando sea posible.
6. **Generar** listas de IDs (`train.txt`, `val.txt`, `test.txt`), informes
   Markdown completos, gráficas de diagnóstico y manifiestos legibles por
   máquina.

El punto de entrada oficial es:

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 150 --val-size 100 --test-size 100 --workers 64
```

---

## 2. Por qué se separa la construcción del dataset del preprocesado

En el flujo anterior:

```
Consultar muchos candidatos -> Preprocesar TODOS (superficies, features, parches) -> Analizar sesgos -> Dividir en train/val/test
```

Esto tenía varios problemas:

- **Uso de disco**: preprocesar 10,000 candidatos podía requerir cientos de GB
  y días de cómputo.
- **Límites duros**: como el disco era finito, solo se podía explorar un número
  fijo de candidatos.
- **Detección tardía de sesgos**: los sesgos se descubrían después de haberse
  comprometido con el preprocesado completo.
- **Trabajo desperdiciado**: si el dataset necesitaba rebalanceo, había que
  rehacer parte del preprocesado.

El nuevo enfoque separa dos fases distintas:

| Fase | Herramienta | Entrada | Salida |
|---|---|---|---|
| **1. Construcción del dataset** | `build_zinc_dataset.py` | Consultas/listas de candidatos | `train.txt`, `val.txt`, `test.txt`, informes |
| **2. Preprocesado completo** | `preprocess_data.py` | Listas finales de proteínas | Superficies, features, parches, etiquetas |

**Fase 1** decide *qué* proteínas usar. Usa procesamiento ligero temporal y
conserva solo perfiles numéricos (~1 KB por candidato).

**Fase 2** convierte las proteínas elegidas en archivos listos para el modelo.
Solo se ejecuta sobre el conjunto final (típicamente 200-500 proteínas).

---

## 3. Problema biológico: proteínas de unión a Zn

### 3.1 Proteínas, residuos y átomos

Una **proteína** es una cadena (o varias cadenas) de **aminoácidos**. Cada
aminoácido en la cadena se llama **residuo**. Cada residuo está formado por
**átomos** (carbono, nitrógeno, oxígeno, azufre, etc.).

Una proteína se identifica con un código PDB como `1ABC`. Si se selecciona
una cadena específica, el identificador es `1ABC_A`.

### 3.2 Unión a zinc

Un **ion zinc** (Zn^2+) puede unirse a una proteína. No se une a un residuo
entero como un único objeto. En su lugar, está **coordinado** por varios
átomos de residuos cercanos - típicamente átomos de nitrógeno (N), oxígeno
(O) o azufre (S).

Los residuos coordinantes de Zn más comunes son:

- **CYS** (cisteína) - aporta azufre (S)
- **HIS** (histidina) - aporta nitrógeno (N)
- **ASP** (aspartato) - aporta oxígeno (O)
- **GLU** (glutamato) - aporta oxígeno (O)

A veces se abrevian como residuos **CHED**.

### 3.3 Por qué esto importa para machine learning

El modelo de ML **no** ve átomos directamente. Ve una **superficie molecular**
- una malla triangulada (un conjunto de triángulos conectados, como una red
3D) que envuelve la proteína. Cada esquina de triángulo se llama **vértice**,
y el modelo hace predicciones sobre cada vértice. La pregunta es:

> Dada una malla de superficie, ¿qué regiones están asociadas a la unión de Zn-

Para responderla, necesitamos:
- **Ejemplos positivos**: proteínas donde el Zn está presente y su sitio de
  unión puede proyectarse sobre la superficie.
- **Ejemplos negativos**: proteínas sin Zn, emparejadas con las positivas por
  propiedades estructurales para que el modelo no haga trampa usando tamaño
  o número de cadenas.

---

## 4. Qué es una proteína positiva

Un **candidato positivo** es una proteína que contiene evidencia de un sitio
de unión a Zn. El builder aplica los siguientes criterios:

### 4.1 Origen

Los candidatos positivos provienen de:
- **Consultas RCSB**: entradas protein-only que contienen un componente no
  polimérico Zn (`nonpolymer_comp_id = ZN`). La consulta prueba múltiples
  rutas de atributos Zn para robustez.
- **Listas del usuario**: archivos de texto (un ID por línea) o CSV con
  métricas preexistentes.

### 4.2 Detección de Zn

El builder parsea el archivo PDB y busca:
- Registros `HETATM` con elemento `ZN`, nombre de residuo `ZN` o nombre de
  átomo `ZN`.
- **Ocupancia** mínima de 0.5 (configurable mediante `min_zn_occupancy`).

### 4.3 Verificación de coordinación

Para ser biológicamente significativo, un ion Zn debe estar **coordinado** -
es decir, sujeto por interacciones químicas con átomos cercanos de la
proteína. El builder verifica tres condiciones para un **sitio válido**:

- Al menos **2 residuos coordinantes** (aminoácidos distintos) tienen átomos
  a menos de `coordination_distance` Å del Zn (por defecto 2.8 Å, aproximadamente
  la longitud de un enlace Zn-N o Zn-S).
- Al menos **2 átomos coordinantes** son **elementos donores**: N (nitrógeno),
  O (oxígeno) o S (azufre). Estos elementos pueden ceder densidad electrónica
  al Zn, formando una interacción estable.
- Al menos un átomo pesado de proteína (no hidrógeno) está a menos de
  `nearby_protein_distance` Å (por defecto 4.0 Å). Esto rechaza iones Zn que
  flotan lejos de la proteína - típicamente artefactos de cristalización,
  no sitios de unión reales.

### 4.4 Tiers de calidad

Los candidatos positivos se clasifican según la naturaleza de sus sitios Zn:

| Tier | Condición | Significado |
|---|---|---|
| `high_confidence` | 10 <= vértices positivos <= 20% de la superficie | Sitio bien definido |
| `small_site` | Menos de 10 vértices hard-positivos | Sitio real pero pequeño; más difícil de aprender |
| `large_site` | Más del 20% de la superficie es positiva | Posible artefacto de cristalización |
| `multi_site` | Múltiples sitios Zn válidos | Proteína une Zn en varios lugares |

El perfil `quality_profile` controla qué tiers se aceptan:
- `strict`: solo `high_confidence`
- `balanced`: excluye `large_site` (recomendado)
- `relaxed`: acepta todos los tiers

---

## 5. Qué es una proteína negativa limpia

Un **negativo limpio** es una proteína que, según podemos determinar por su
registro PDB, **no** contiene Zn ni otros metales, y no está anotada como
de unión a metales.

### 5.1 Origen

Los candidatos negativos provienen de:
- **Consultas RCSB**: entradas protein-only con `nonpolymer_entity_count = 0`
  (sin componentes no poliméricos).
- **Listas del usuario**.

### 5.2 Filtros aplicados

Cada candidato negativo se verifica:

1. **Presencia de Zn**: si `has_zn` es true o `n_zn_total > 0`, se rechaza.
   Razón: `negative_contains_zn_in_structure`.

2. **Presencia de metales**: si los flags `contains_metal`/`has_metal` son
   true, se rechaza. Razón: `negative_contains_metal`.

3. **Filtro de anotaciones de texto** (activado por defecto): los campos de
   cabecera, título, compuesto y fuente del PDB se buscan para términos
   sospechosos:

   ```
   zinc, zn, metal-binding, metal binding, metalloprotein, metalloenzyme,
   zinc finger, metalloprotease, metallopeptidase, zinc-dependent, metal-dependent
   ```

   Una coincidencia significa que la estructura está anotada como relacionada
   con metales, haciéndola arriesgada como ejemplo negativo.
   Razón: `negative_suspicious_text_annotation`.

   Se desactiva con `--no-negative-text-filter`.

### 5.3 Advertencia importante

Estos filtros reducen el riesgo de negativos mal etiquetados, pero **no**
prueban que una proteína nunca pueda unir Zn. Algunas proteínas pueden unir
Zn bajo condiciones específicas no capturadas en el registro PDB. Esta es una
limitación inherente al uso de bases de datos estructurales para ejemplos
negativos.

---

## 6. Búsqueda de candidatos

### 6.1 API de búsqueda RCSB PDB

El builder consulta la [API de búsqueda RCSB v2](https://search.rcsb.org/)
para obtener IDs de proteínas candidatas. Se usan dos consultas:

**Consulta positiva:**
```
Entradas protein-only Y componente no polimérico Zn presente
```

**Consulta negativa:**
```
Entradas protein-only Y nonpolymer_entity_count = 0
```

### 6.2 Control de lotes

| Parámetro | Por defecto | Significado |
|---|---|---|
| `query_batch_size` | 1000 | IDs por llamada API |
| `max_positive_query_batches` | 5 | Lotes máximos para positivos |
| `max_negative_query_batches` | 5 | Lotes máximos para negativos |

Con valores por defecto: hasta 5,000 IDs positivos y 5,000 negativos.

### 6.3 Fuentes alternativas

En lugar de (o además de) consultas RCSB, puedes proporcionar:

- **`--dataset-summary`**: ruta a un `dataset_summary.csv` de una ejecución
  previa de preprocesado NNAF.
- **`--positive-candidates`**: archivo de texto (un ID por línea) o CSV.
- **`--negative-candidates`**: archivo de texto o CSV.

---

## 7. Procesamiento temporal de candidatos

Para candidatos que vienen de consultas RCSB (solo IDs, sin métricas), el
builder realiza **procesamiento ligero temporal**:

### 7.1 Flujo por candidato

1. **Crear directorio temporal aislado**: `_tmp/candidates/<pdb_id>_<uuid>/`
2. **Descargar PDB** desde RCSB (~1-5 MB).
3. **Parsear PDB** para extraer metadatos atómicos.
4. **Opcional: generar superficie temporal** (si `surface_backend: masif`):
   - Ejecutar **MSMS** (Michel Sanner's Molecular Surface) para generar una
     **superficie excluida de solvente**: imagina hacer rodar una bola del
     tamaño del agua sobre los átomos de la proteína; la superficie es donde
     la bola toca. Es más realista que una superficie de esferas simples
     porque respeta grietas y bolsillos accesibles a moléculas pequeñas.
   - Leer la malla resultante (vértices y triángulos) del archivo PLY.
   - Calcular **área superficial** (suma de áreas de triángulos).
   - Calcular **concavidad** aproximada (comparando la orientación de cada
     vértice con sus vecinos; valores positivos = forma de bolsillo).
   - **Borrar el archivo PLY inmediatamente** después de extraer las métricas.
   - **NO se ejecuta APBS** (cálculo de carga electrostática), **ni pdb2pqr**
     (protonación), **ni extracción de features**, **ni construcción de parches**.
     Solo se genera la malla geométrica mínima.
5. **Extraer perfil ligero** (~50 campos, ~1 KB).
6. **Eliminar todos los archivos temporales pesados**.
7. **Conservar solo el perfil** en el manifiesto de candidatos.

### 7.2 Política de archivos temporales

| Flag | Efecto |
|---|---|
| (por defecto) | Eliminar todo tras extraer métricas |
| `--keep-temp` | Conservar todos los directorios temporales (depuración) |
| `--keep-temp-failures` | Conservar solo directorios de candidatos fallidos |

### 7.3 Backend de superficie

| Backend | Descripción | RAM por candidato |
|---|---|---|
| `none` | Sin generación de superficie. Solo métricas PDB (n_atoms, n_residues, n_chains). **Recomendado para pools grandes de candidatos.** | ~5 MB |
| `masif` | Genera malla MSMS, extrae n_vertices, área superficial y concavidad. El PLY se borra inmediatamente. NO ejecuta APBS ni construye parches. Requiere la herramienta MSMS instalada. | ~50 MB |

---

## 8. Métricas extraídas por candidato

Cada candidato produce un perfil de ~70 campos. La disponibilidad de cada
métrica depende de si se usa `surface_backend: none` (solo PDB) o
`surface_backend: masif` (PDB + malla MSMS).

> **Leyenda:**  = disponible con ambos backends |  = solo con `masif` |
>  = no disponible (requiere APBS o preprocesado completo)

### A. Identidad y estado -  siempre disponibles

| Métrica | Descripción |
|---|---|
| `protein_id` / `pdb_id` | Identificador canónico de la proteína |
| `binary_label` | 1 = positiva (tiene Zn), 0 = negativa |
| `candidate_status` | Estado en el pipeline: `screened`, `accepted`, `rejected_...`, `error` |
| `sequence_hash` | Hash SHA-1 de las secuencias concatenadas de todas las cadenas |
| `split` | Split asignado (`train`/`val`/`test`) tras la selección |

### B. Tamaño y estructura -  desde el PDB

Miden cuán grande y compleja es la proteína. Son las variables **más importantes**
para control de sesgo: si las positivas son sistemáticamente más pequeñas que las
negativas, un modelo puede clasificar por tamaño en lugar de aprender patrones de Zn.

| Métrica | Descripción |
|---|---|
| `n_atoms` | Número de átomos pesados (no hidrógeno) de la proteína |
| `n_residues` | Número de residuos (aminoácidos) únicos |
| `n_chains` | Número de cadenas proteicas independientes. 1 = monómero, 4 = tetrámero, etc. |
| `chain_ids` | Lista de identificadores de cadena (ej: "A,B,C,D") |
| `sequence_lengths` | Longitud de secuencia por cadena (ej: "A=313,B=280") |

### C. Superficie y malla -  solo con `masif`

Estas métricas describen la malla 3D generada por MSMS. Con `surface_backend: none`
aparecen como `null` y el builder las excluye automáticamente del matching.

| Métrica | Descripción |
|---|---|
| `n_vertices` | Número de puntos (vértices) de la malla de superficie |
| `n_faces` | Número de triángulos de la malla |
| `surface_area` | Área superficial total en Å^2 (suma de áreas de todos los triángulos) |
| `mesh_density` | Densidad de vértices por Å^2. Valores más altos = malla más fina y detallada |

### D. Distribución de concavidad -  solo con `masif`

La **concavidad** mide cuánto se parece cada punto de la superficie a un bolsillo.
Se calcula comparando la orientación (normal) de cada vértice con la dirección hacia
sus vecinos: si la normal apunta *hacia fuera* pero los vecinos están *hacia dentro*,
el vértice es cóncavo (forma de bolsillo). Valores positivos = cóncavo, negativos = convexo.

El builder calcula **estadísticos de la distribución completa** de concavidad, no solo
la media. Esto es fundamental porque dos proteínas pueden tener la misma concavidad
*media* pero distribuciones muy distintas (una con muchos bolsillos pequeños, otra con
un solo bolsillo enorme).

| Métrica | Descripción | ¿En balance- |
|---|---|---|
| `mean_concavity` | Media de concavidad en todos los vértices | Sí - soft_balance |
| `median_concavity` | Mediana (percentil 50). Robusta a valores extremos | Sí - soft_balance |
| `std_concavity` | Desviación estándar. Mide cuánto varía la concavidad en la superficie | Sí - soft_balance |
| `iqr_concavity` | Rango intercuartílico (P75 - P25). Robusto a outliers | Sí - soft_balance |
| `skew_concavity` | Asimetría de la distribución. >0 = cola hacia bolsillos profundos | No - audit_only |
| `p5_concavity` | Percentil 5: valor por debajo del cual está el 5% más cóncavo | No - audit_only |
| `p25_concavity` / `p75_concavity` | Percentiles 25 y 75 (cuartiles) | No - audit_only |
| `p95_concavity` | Percentil 95: los bolsillos más extremos | No - audit_only |
| `max_concavity` | El valor máximo de concavidad en toda la superficie | No - audit_only |
| `fraction_vertices_high_concavity` | Fracción de vértices por encima del percentil 90 | No - audit_only |

### E. Proximidad Zn-superficie -  solo con `masif`, solo para positivos

Estas métricas miden la relación espacial entre los átomos de Zn y la superficie.
Son **derivadas de la etiqueta** (no existen en negativos) y por tanto son
**solo auditoría**: nunca se usan para matching o balanceo.

| Métrica | Descripción |
|---|---|
| `min_distance_zn_to_surface` | Distancia mínima desde cualquier átomo de Zn al vértice más cercano de la superficie (Å) |
| `n_vertices_near_zn` | Número de vértices de la superficie a <=6 Å de algún átomo de Zn |
| `fraction_vertices_near_zn` | Fracción de la superficie que está cerca del Zn |
| `mean_concavity_near_Zn` | Concavidad media de los vértices cercanos al Zn |
| `max_concavity_near_Zn` | Concavidad máxima entre los vértices cercanos al Zn |

### F. Validación del sitio Zn -  desde el PDB

El builder analiza cada átomo de Zn individualmente. Un sitio es **válido** si tiene
>=2 residuos coordinantes Y >=2 átomos donores (N, O, S) a <=2.8 Å. Esta validación
ocurre durante el parseo del PDB, sin necesidad de superficie.

| Métrica | Descripción |
|---|---|
| `n_zn_total` | Número total de átomos de Zn encontrados en el PDB |
| `n_valid_zn_sites` | Zn átomos que pasan los filtros de coordinación |
| `n_rejected_zn_sites` | Zn átomos rechazados (coordinación insuficiente) |
| `n_coordinating_residues` | Número total de residuos que coordinan algún Zn |
| `n_coordinating_atoms` | Número total de átomos donores que coordinan algún Zn |
| `positive_quality_tier` | Clasificación del sitio: `high_confidence`, `small_site`, `large_site`, `multi_site` |

### G. Métricas NO disponibles (requieren APBS o preprocesado completo) - 

Estas métricas aparecen como `null` en el builder. Se calcularán durante la
**Fase 2** (preprocesado completo con `preprocess_data.py`) para las proteínas
finalmente seleccionadas.

| Métrica | Qué mide | Por qué no está disponible |
|---|---|---|
| `mean_charge` | Carga electrostática media | Requiere APBS (cálculo de potencial electrostático) |
| `mean_hbond` / `mean_hphob` | Puentes de hidrógeno / hidrofobicidad | Requiere APBS + asignación de features |
| `mean_shape_index` / `mean_ddc` | Curvatura geométrica (shape index, DDC) | Requiere extracción de features por vértice |
| `mean_patch_size`, `mean_patch_effective_radius` | Estadísticas de parches | Requiere construcción de parches (miles por proteína) |
| `n_positive_vertices_hard`, `mean_soft_label` | Etiquetas de sitio Zn sobre la superficie | Requiere proyección Zn->superficie + distancias geodésicas |

---

## 9. Métricas pre-label vs derivadas de la etiqueta

Esta distinción es **el concepto más importante** para construir un dataset
no sesgado. Clasificamos cada métrica en uno de tres grupos.

### 9.1 Métricas pre-label - existen en ambas clases

**Definición:** métricas que se pueden calcular **sin saber** si la proteína
tiene Zn o no. Existen y tienen sentido tanto en positivas como en negativas.

**Por qué importa:** estas son las únicas que pueden usarse para matching y
balanceo. Si una diferencia aparece en una métrica pre-label, probablemente
es un sesgo que hay que corregir.

**Ejemplos concretos de nuestra configuración:**

```yaml
bias:
  hard_balance:    # Diferencias aquí -> casi seguro sesgo
    - n_atoms         # "¿Las positivas son más pequeñas-"
    - n_residues
    - n_chains        # "¿Las positivas tienen menos cadenas-"
    - n_vertices      # "¿Las positivas tienen superficies más pequeñas-"
    - surface_area

  soft_balance:    # Diferencias aquí -> posible sesgo o biología real
    - mesh_density
    - mean_concavity        # "¿Las positivas son más cóncavas-"
    - median_concavity      # Mediana: robusta a valores extremos
    - std_concavity         # "¿La concavidad varía más en positivas-"
    - iqr_concavity         # Rango intercuartílico: dispersión robusta
```

### 9.2 Métricas derivadas de la etiqueta - solo existen para positivos

**Definición:** métricas que dependen de conocer la presencia y localización
del Zn. No existen o no tienen sentido en proteínas negativas.

**Por qué importa:** usarlas para matching sería absurdo - estarías exigiendo
que los negativos "parezcan tener Zn". Son **solo auditoría**: se calculan,
se reportan, se grafican, pero **nunca** afectan a la selección.

**Ejemplos concretos:**

```yaml
bias:
  audit_only:      # Reportado, NUNCA usado para selección
    - n_valid_zn_sites           # Los negativos tienen 0 por definición
    - n_coordinating_residues    # Ídem
    - n_coordinating_atoms       # Ídem
    - mean_concavity_near_Zn     # Requiere saber dónde está el Zn
    - max_concavity_near_Zn      # Ídem
    - fraction_vertices_near_Zn  # Ídem
    - min_distance_zn_to_surface # Ídem
    - n_positive_vertices_hard   # Solo existe tras proyectar Zn->superficie
    - positive_vertex_fraction_hard
    - mean_soft_label / max_soft_label
    - n_positive_patches / positive_patch_fraction
```

### 9.3 Variables de concavidad: ¿por qué unas son balance y otras auditoría-

La concavidad merece una explicación aparte porque aparecen muchas variantes.

**En soft_balance** (se usan para matching):
- `mean_concavity`, `median_concavity` - la forma *típica* de la superficie
- `std_concavity`, `iqr_concavity` - cuánto *varía* la forma

Estas existen en ambas clases. Si las positivas son sistemáticamente más
cóncavas que las negativas, puede ser un atajo que el modelo explote
("si es cóncavo -> positivo"). El builder intenta igualarlas.

**En audit_only** (no se usan para matching):
- `p95_concavity`, `max_concavity` - los bolsillos *extremos*
- `skew_concavity` - la *asimetría* de la distribución
- `mean_concavity_near_Zn` - concavidad *cerca del Zn*

Los bolsillos extremos pueden ser biológicamente relevantes para la unión
a Zn. Forzar a que positivos y negativos tengan la misma cantidad de
bolsillos extremos podría eliminar la señal que queremos aprender.

### 9.4 El validador protege contra errores

Si accidentalmente pones una variable derivada de la etiqueta en
`hard_balance` o `soft_balance`, el builder **rechaza la configuración**
con un error claro antes de empezar:

```
ValueError: 'n_valid_zn_sites' is label-derived and cannot be in hard_balance.
           Move it to audit_only.
```

---

## 10. Estrategia de mitigación de sesgos

El builder **no** intenta hacer positivas y negativas idénticas. Algunas
diferencias son biología real. El objetivo es prevenir **atajos triviales**:

| Atajo peligroso | Por qué es un problema |
|---|---|
| Positivas siempre pequeñas, negativas siempre enormes | El modelo clasifica por tamaño, no por Zn |
| Positivas con 1 cadena, negativas con 5 cadenas | El modelo aprende a contar cadenas |
| Train y test con distribuciones muy distintas | El modelo no puede generalizar |
| Negativas sin concavidad, positivas con concavidad extrema | El modelo usa concavidad como proxy |

### 10.3 Estrategias de matching - explicación detallada

Tres algoritmos controlan cómo se emparejan positivos y negativos para los
splits. Cada uno representa un equilibrio distinto entre calidad de balance,
velocidad y robustez.

#### nearest_neighbor (recomendado)

**Cómo funciona, paso a paso:**
1. Para cada candidato, se toman los valores de todas las variables de balance
   (n_atoms, n_chains, surface_area, mean_concavity, etc.) y se colocan en un
   vector - una lista de números, como una coordenada en espacio multidimensional.
2. **Escalado robusto** de cada variable: se resta la mediana y se divide por
   el rango intercuartílico (IQR). Esto evita que variables con rangos grandes
   (como n_atoms, de 500-10,000) dominen a variables con rangos pequeños (como
   shape_index, de -1 a +1).
3. Para cada proteína positiva (procesada en orden aleatorio), se busca la
   **negativa no emparejada más cercana** por distancia euclídea en este espacio
   escalado.
4. La positiva y su negativa emparejada forman un **par indivisible**.
5. Los pares se ordenan por distancia de matching (más cercanos primero) y se
   asignan a train/val/test como unidades, asegurando que cada split recibe los
   pares mejor emparejados.

**Por qué funciona bien:** Los pares están fuertemente emparejados, por lo que
dentro de cada split positivas y negativas tienen perfiles estructurales
similares. El sesgo entre clases se minimiza.

**Limitación:** Si el pool de negativos es pequeño, las últimas positivas
pueden recibir malos emparejamientos (los mejores negativos ya están cogidos).

#### matched_pairs (agrupación gruesa)

**Cómo funciona, paso a paso:**
1. Se agrupan independientemente positivos y negativos en **bins gruesos**
   basados en categorías simples: pequeño/mediano/grande (n_vertices),
   1/2-3/4+ (n_chains), pequeño/mediano/grande (surface_area).
2. Dentro de cada bin, se barajan aleatoriamente positivos y negativos, y se
   emparejan (primer positivo con primer negativo, segundo con segundo, etc.).
3. Los pares se asignan a splits como en nearest_neighbor.

**Por qué funciona:** Los bins fuerzan que los pares compartan categorías
estructurales gruesas (tamaño, número de cadenas). Es más simple y robusto que
calcular distancias cuando las métricas son ruidosas o incompletas.

**Limitación:** Pares dentro del mismo bin pueden diferir en variables más
finas (carga, concavidad). Menos preciso que nearest_neighbor.

#### greedy (codicioso)

**Cómo funciona, paso a paso:**
1. Se baraja aleatoriamente la lista de positivos y la de negativos.
2. Se toman los primeros N positivos y N negativos para llenar las cuotas.
3. Si el **reemplazo** está activado (Sección 13), candidatos nuevos que
   lleguen después pueden expulsar a los ya seleccionados si el cambio reduce
   el BiasScore.

**Por qué usarlo:** Es la estrategia más rápida - no requiere cálculo de
distancias. Funciona bien cuando el pool de candidatos está naturalmente
balanceado (todos los candidatos vienen de consultas PDB similares).

**Limitación:** Sin reemplazo, el sesgo depende completamente del azar del
barajado. Con reemplazo activado, se convierte en un algoritmo simple de
mejora iterativa.

### 10.2 Roles de variables y sus umbrales

Cada variable tiene un rol asignado en la configuración que determina
cómo de agresivamente el builder intenta equilibrarla:

| Rol | Objetivo SMD | Comportamiento | Variables (config actual) |
|---|---|---|---|
| `hard_balance` | < 0.1 (ideal) | Diferencias grandes disparan reemplazo activo de candidatos | `n_atoms`, `n_residues`, `n_chains`, `n_vertices`, `surface_area` |
| `soft_balance` | < 0.2 (aceptable) | Diferencias moderadas son toleradas; se usan como criterio de desempate entre candidatos similares | `mesh_density`, `mean_concavity`, `median_concavity`, `std_concavity`, `iqr_concavity` |
| `audit_only` | - (no se balancea) | Se calculan, reportan y grafican, pero nunca afectan a la selección. Incluyen todas las variables derivadas de la etiqueta y estadísticos extremos | 20 variables (ver sección 9) |

**¿Por qué `std_concavity` e `iqr_concavity` en soft_balance-**

Dos proteínas pueden tener la misma concavidad *media* pero distribuciones
muy distintas:
- Una proteína con un solo bolsillo enorme y el resto plano
- Otra proteína con muchos bolsillos pequeños repartidos

La media sería igual en ambas, pero la *desviación estándar* y el *IQR*
capturan esa diferencia. Si las positivas tienden a tener un solo bolsillo
(alta std) y las negativas muchos bolsillos pequeños (baja std), el modelo
podría usar esa diferencia como atajo. El builder lo detecta y corrige.
| `audit_only` | Reportado, nunca afecta la selección |

---

## 11. Fórmulas de sesgo

### 11.1 Standardized Mean Difference (SMD)

$$\text{SMD}_j = \frac{\mu_{pos,j} - \mu_{neg,j}}{\sqrt{(\sigma_{pos,j}^2 + \sigma_{neg,j}^2)/2}}$$

| \|SMD\| | Estado |
|---|---|
| < 0.1 | Ideal |
| 0.1 - 0.2 | Aceptable |
| 0.2 - 0.5 | Preocupante |
| >= 0.5 | Problemático |

Se prefiere SMD sobre p-values porque con suficientes datos, diferencias
trivialmente pequeñas se vuelven "estadísticamente significativas".

### 11.2 BiasScore compuesto

$$\text{BiasScore} = \sum_j w_j \cdot \max(0, |\text{SMD}_j| - \tau_j)^2$$

- $w_j$: peso de la variable (configurable)
- $\tau_j$: tolerancia (0.1 para hard_balance, 0.2 para soft_balance)
- Solo se penaliza el exceso sobre el umbral

### 11.3 Distancia de matching (modo nearest-neighbor)

$$D(p,n) = \sqrt{\sum_j \left(\frac{x_{p,j} - x_{n,j}}{s_j}\right)^2}$$

Donde $s_j$ es el **rango intercuartílico (IQR)** de la variable $j$ - la
diferencia entre el percentil 75 y el percentil 25. Se prefiere el IQR sobre
la desviación estándar porque no se distorsiona con valores atípicos. Este
escalado robusto evita que variables con rangos numéricos grandes (como
n_atoms, de cientos a decenas de miles) dominen a variables con rangos
pequeños (como shape_index, de -1 a +1).

---

## 12. Construcción de splits

### 12.1 Tamaños absolutos (recomendado)

```bash
python scripts/dataset/build_zinc_dataset.py --train-size 150 --val-size 100 --test-size 100
```

Produce:
- **train**: 75 positivas + 75 negativas
- **val**: 50 positivas + 50 negativas
- **test**: 50 positivas + 50 negativas

**Reglas:**
- Cada tamaño debe ser **par** (balance 50/50).
- El builder **no** genera silenciosamente splits más pequeños.
- Usa `--allow-smaller` para aceptar un dataset reducido.

### 12.2 Prevención de fugas

`sequence_hash` (hash SHA-1 de las secuencias concatenadas de todas las
cadenas) evita que la misma secuencia proteica aparezca en diferentes
splits. Para control de **homología** (proteínas con, por ejemplo, 40% de
identidad de secuencia - es decir, que comparten el 40% de aminoácidos en
el mismo orden, y por tanto probablemente tienen estructuras y funciones
similares), se recomienda usar **CD-HIT** o **MMseqs2** como paso previo.
Estas herramientas agrupan proteínas por similitud de secuencia; así se puede
garantizar que todas las proteínas de un mismo grupo van al mismo split.

---

## 13. Estrategia de reemplazo

1. **Llenado inicial**: candidatos asignados a splits hasta cuotas.
2. **Cálculo de BiasScore**.
3. **Evaluación de reemplazo**: al llegar nuevos candidatos, se verifica si
   reemplazar alguno reduce el BiasScore.
4. **Criterios**: mejora > `min_replacement_improvement` (0.01), máximo
   `max_replacements` (50) reemplazos totales.

Todos los reemplazos se registran en `replacement_history.csv`.

---

## 14. Estrategia de uso de disco y RAM

El builder está diseñado para **no acumular datos en RAM**. Cada candidato sigue
este ciclo de vida:

```
Worker descarga PDB (~2 MB en disco)
  -> Parsea átomos (~5 MB en RAM, liberado al terminar)
  -> [Opcional] MSMS genera malla 3D (~50 MB en disco temp, leída a RAM)
  -> Calcula métricas (n_vertices, área, concavidad)
  -> Borra archivo PLY y arrays numpy
  -> gc.collect() fuerza liberación de memoria
  -> Devuelve solo ~60 valores escalares (~500 bytes)
```

Ese perfil de ~500 bytes:
1. **Se escribe inmediatamente a disco** (`candidate_manifest.jsonl`, append-only).
2. **Se alimenta a un buffer acotado** en RAM (máximo `max_candidate_buffer_per_class` = 500 por clase, total 1000).
3. Si el buffer se llena, **los peores candidatos son expulsados** (eliminados de RAM, ya están guardados en JSONL).

**Qué hay en RAM en cualquier momento:**

| Componente | Tamaño típico | ¿Crece- |
|---|---|---|
| Lote de IDs pendientes (~2000) | ~400 KB | No, se reemplaza cada lote |
| Workers en vuelo (max_in_flight=128) | 5-50 MB c/u durante MSMS | No, limitado por `max_in_flight` |
| Buffers de candidatos aceptados | ~1 MB (1000 x 1 KB) | No, limitado por `max_candidate_buffer_per_class` |
| Contadores y hashes | < 1 MB | No |
| **Total** | **~50-500 MB estable** | **No crece con el tiempo** |

**Qué NO se guarda en RAM:**
- Mallas 3D (PLY): se leen, se calculan métricas, se borran
- Arrays numpy de features: no se generan (el pipeline mínimo no usa APBS)
- Parches (patches): no se construyen
- Etiquetas (labels): no se generan
- Logs completos: solo se guarda un resumen de error
- El manifiesto completo: se escribe incrementalmente en JSONL

### 14.1 Cómo verificarlo

El builder genera `memory_usage.csv` con el uso de RSS (Resident Set Size)
del proceso cada N candidatos:

```csv
timestamp,processed_candidates,buffer_pos,buffer_neg,in_flight,bias_score,parent_rss_gb
2026-05-29T15:30:00,100,85,90,64,0.45,2.341
2026-05-29T15:35:00,200,180,175,60,0.38,2.450
2026-05-29T15:40:00,300,275,280,58,0.32,2.510
```

La columna `parent_rss_gb` debe estabilizarse (no crecer sin límite).
Controla el intervalo con `--memory-log-interval 10`.

### 14.2 Política de archivos temporales

| Flag | Efecto |
|---|---|
| (por defecto) | Eliminar todo tras extraer métricas |
| `--keep-temp` | Conservar todos los directorios temporales (depuración) |
| `--keep-temp-failures` | Conservar solo directorios de candidatos fallidos |

---

## 15. Ejecución en paralelo y control de RAM

Cada worker procesa un candidato en su propio directorio temporal.

### 15.1 Parámetros clave

| Parámetro | Por defecto | Significado |
|---|---|---|
| `--workers` | 4 | Número de workers paralelos |
| `--max-in-flight` | workers x 2 | **Máximo de tareas concurrentes.** El parámetro más importante para controlar RAM. Cada tarea en vuelo puede usar 5-50 MB. |
| `--max-buffer-per-class` | 500 | Máximo de candidatos aceptados en RAM por clase (positivos/negativos) |
| `--memory-log-interval` | 10 | Cada cuántos candidatos se registra el uso de RAM en `memory_usage.csv` |

### 15.2 Guía de valores según hardware

| Entorno | `--workers` | `--max-in-flight` | RAM esperada |
|---|---|---|---|
| Portátil / depuración | 1-2 | 2-4 | ~50-200 MB |
| Workstation | 4-8 | 8-16 | ~200-500 MB |
| Nodo de clúster (sin MSMS) | 32-64 | 64-128 | ~500 MB-2 GB |
| Nodo de clúster (con MSMS) | 16-32 | 32-64 | ~2-8 GB |

### 15.3 Si la RAM crece sin límite

1. Reduce `--max-in-flight` (prueba con `--workers 8 --max-in-flight 16`)
2. Usa `surface_backend: none` (sin generación de malla 3D)
3. Reduce `--max-buffer-per-class 100`
4. Revisa `memory_usage.csv` para ver qué componente crece
5. Si usas MSMS, pon `max_tasks_per_child: 10` en el YAML para reciclar workers

---

## 16. Archivos de salida

```text
dataset_build_output/
|-- dataset_builder_report.md          # Informe completo
|-- dataset_builder_summary.json        # Resumen JSON
|-- candidate_manifest.csv / .jsonl     # Todos los candidatos
|-- selected_manifest.csv               # Aceptados
|-- rejected_manifest.csv               # Rechazados
|-- replacement_history.csv             # Historial de reemplazos
|-- balance_before_matching.csv         # Balance inicial
|-- balance_after_matching.csv          # Balance final
|-- matching_pairs.csv                  # Pares emparejados
|-- dataset_build.log                   # Log completo
|-- dataset_build_status.json           # Estado de la ejecución
|-- figures/                            # Gráficas de diagnóstico
`-- dataset/                            # LISTAS FINALES
    |-- train.txt / val.txt / test.txt
    |-- positives.txt / negatives.txt / all.txt
    |-- train_positive.txt / train_negative.txt
    |-- val_positive.txt / val_negative.txt
    |-- test_positive.txt / test_negative.txt
    `-- summary.json
```

Las listas son explícitas de forma intencionada. Los splits usan:

```text
protein_id split binary_label
```

Por ejemplo:

```text
1ABC_A train 1
2DEF_B train 0
```

Las listas auxiliares de positivos/negativos pueden omitir el split, pero
mantienen la etiqueta:

```text
1ABC_A 1
2DEF_B 0
```

El entrenamiento usa solo este `binary_label` a nivel de proteína. Los labels
de parche generados en el preprocesado no se usan como targets de entrenamiento.

---

## 17. Informes y gráficas

### 17.1 dataset_builder_report.md

El informe principal es un documento Markdown completo y didáctico. Está
pensado para que un tutor o revisor pueda entender la construcción del dataset
sin abrir manualmente todos los CSV. Incluye:

1. Resumen ejecutivo
2. Configuración usada
3. Tamaños solicitados y obtenidos
4. Fuentes de candidatos
5. Cómo se buscaron positivos
6. Cómo se buscaron negativos
7. Criterios de aceptación y rechazo
8. Razones de rechazo más frecuentes
9. Glosario de métricas
10. Variables usadas para matching
11. Variables solo de auditoría
12. Explicación de SMD, BiasScore y distancia de matching
13. Tabla de contribuciones al BiasScore
14. Distribución de distancias de matching
15. Balance antes y después del matching
16. Construcción final de splits
17. Control de fugas
18. Figuras incrustadas o referenciadas
19. Recomendaciones automáticas
20. Listado de archivos generados

Todas las tablas Markdown generadas automáticamente pasan por un renderizador
central que escapa `|`, barras invertidas y saltos de línea dentro de las
celdas. Así, una razón de rechazo como `metal|zinc annotation` no rompe la
tabla.

También se escribe un archivo hermano
`dataset_builder_report.md.validation.txt`. Contiene `OK` si el informe valida
correctamente, o avisos sobre tablas rotas, figuras inexistentes o enlaces del
índice que no apuntan a ninguna sección.

### 17.2 Explicación de métricas en el informe

El informe separa las métricas por función:

- **Métricas pre-label**: existen antes de construir las etiquetas Zn. Son las
  métricas válidas para matching y detección de sesgos. Ejemplos:
  `n_atoms`, `n_residues`, `n_chains`, `n_vertices`, `surface_area`,
  `mesh_density`, `mean_shape_index`, `mean_ddc`, `mean_concavity`,
  `mean_charge`.
- **Métricas derivadas de etiqueta**: dependen de las etiquetas Zn o de la
  presencia de sitios Zn aceptados. Sirven para auditar el dataset final, pero
  no deben usarse para elegir negativos. Ejemplos: `n_valid_zn_sites`,
  `n_positive_vertices_hard`, `positive_patch_fraction`, `mean_soft_label`.

En modo de consulta PDB-only, el builder puede recopilar IDs candidatos y
metadatos básicos, pero no conoce todavía las etiquetas de superficie, las
etiquetas de parche ni los soft labels finales. Por eso el informe marca
métricas como `positive_patch_fraction` como **no disponibles en modo
PDB-only**. Para usarlas, primero ejecuta el preprocesado completo sobre las
listas candidatas y después vuelve a lanzar el builder usando el
`dataset_summary.csv` generado.

El informe explica las estadísticas principales con datos de entrada, fórmula e
interpretación.

Standardized Mean Difference:

$$
SMD_j =
\frac{\mu_{pos,j} - \mu_{neg,j}}
{\sqrt{(\sigma_{pos,j}^2 + \sigma_{neg,j}^2)/2}}
$$

BiasScore compuesto:

$$
BiasScore = \sum_j w_j \max(0, |SMD_j| - \tau_j)^2
$$

Distancia de matching nearest-neighbor:

$$
D(p,n) =
\sqrt{
\sum_j
\left(
\frac{x_{p,j} - x_{n,j}}{s_j}
\right)^2
}
$$

Interpretación:

- `|SMD| < 0.1`: balance ideal.
- `0.1 <= |SMD| < 0.2`: normalmente aceptable.
- `0.2 <= |SMD| < 0.5`: revisar.
- `|SMD| >= 0.5`: diferencia fuerte.

### 17.3 Figuras

El builder genera 9 gráficas de calidad académica (estilo seaborn, 200 DPI,
paleta adaptada para daltonismo):

| Figura | Qué muestra |
|---|---|
| `balance_smd_before_after.png` | Barras agrupadas: \|SMD\| antes vs después. Líneas en 0.1 (ideal) y 0.2 (aceptable). |
| `distributions_by_label.png` | Violin plots + cuartiles de 9 variables clave: positivas vs negativas. |
| `split_consistency.png` | Boxplots train/val/test: verifica que los splits tienen distribuciones similares. |
| `matching_distance_histogram.png` | Histograma de distancias de matching entre pares, con mediana. |
| `bias_score_evolution.png` | Evolución del BiasScore durante la búsqueda. Debe estabilizarse. |
| `rejection_reasons.png` | Barras horizontales con razones de rechazo (top 15). |
| `correlation_heatmap.png` | Mapa de calor triangular de correlaciones de Pearson entre variables. |
| `ecdf_by_label.png` | ECDF (distribución empírica acumulada): la forma más rigurosa de comparar dos distribuciones. Curvas solapadas = idénticas. |
| `dataset_composition.png` | Doble tarta: tamaños de split + balance positivas/negativas. |

---

## 18. Cómo ejecutar

### Ejemplo mínimo

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 150 --val-size 100 --test-size 100 --workers 8
```

### Ejemplo completo con consultas RCSB

```bash
python scripts/dataset/build_zinc_dataset.py --config configs/dataset/zinc_dataset.yaml --train-size 200 --val-size 100 --test-size 100 --query-rcsb --max-pos-batches 10 --max-neg-batches 10 --workers 16 --resume --continue-on-error
```

---

## 19. Cómo interpretar la salida

### 19.1 Primer vistazo

Abre `dataset_build_status.json`:

```json
{"status": "success", "message": "Dataset build completed (streaming mode)."}
```

Si `status` es `failed`, inspecciona `dataset_build.log`.

### 19.2 Tamaños de split

Abre `dataset/summary.json` y verifica:

```json
{"n_train": 150, "n_train_positive": 75, "n_train_negative": 75,
 "n_val": 100, "n_val_positive": 50, "n_val_negative": 50,
 "n_test": 100, "n_test_positive": 50, "n_test_negative": 50}
```

Cada split debe tener igual número de positivas y negativas.

### 19.3 Interpretar el BiasScore

El log muestra una interpretación automática:

```
[INFO] BiasScore: 0.452 (45% of max allowed 1.0) - ACCEPTABLE
[INFO]   Variables: 3 ideal, 4 acceptable, 1 concerning, 0 problematic
[INFO]   Worst variable: n_chains (SMD=0.234)
```

**Cómo leerlo:**
- **45% del máximo**: qué tan lejos estás del límite. <50% = muy bien, >80% = preocupante.
- **3 ideal, 4 acceptable, 1 concerning**: desglose por variable. Si hay "problematic", revisa esa variable.
- **Worst variable**: la que más contribuye al sesgo. Concéntrate en ella si necesitas mejorar.

**Umbrales de SMD por variable:**

| \|SMD\| | Clasificación | Significado |
|---|---|---|
| < 0.1 | Ideal | Las distribuciones son prácticamente iguales |
| 0.1 - 0.2 | Aceptable | Diferencia pequeña, probablemente irrelevante |
| 0.2 - 0.5 | Preocupante | El modelo podría detectar esta diferencia |
| >= 0.5 | Problemático | Fuerte señal de sesgo - investiga |

### 19.4 Verificar gráficas

- `balance_smd_before_after.png`: las barras naranjas (después) deben ser más bajas que las azules (antes).
- `ecdf_by_label.png`: curvas roja y azul deben estar solapadas para variables hard_balance.
- `split_consistency.png`: los tres colores (train/val/test) deben tener distribuciones parecidas.
- `memory_usage.csv`: la columna `parent_rss_gb` debe estabilizarse, no crecer sin límite.

### 19.5 ¿Qué hago si el BiasScore es demasiado alto-

1. Aumenta `max_positive_query_batches` y `max_negative_query_batches` para tener más candidatos donde elegir.
2. Cambia a `selection_mode: nearest_neighbor` (mejor matching que greedy).
3. Activa `surface_backend: masif` para tener métricas de concavidad que ayuden a emparejar mejor.
4. Ajusta los pesos en `variable_weights` para dar más importancia a las variables problemáticas.
5. Relaja `max_bias_score` si las diferencias restantes son biológicamente esperables.

---

## 20. Cómo ejecutar el preprocesado final después

```bash
python scripts/preprocess/preprocess_data.py --protein-list outputs/dataset_build/zinc_v1/dataset/train.txt outputs/dataset_build/zinc_v1/dataset/val.txt outputs/dataset_build/zinc_v1/dataset/test.txt --config configs/preprocess/default.yaml --num-workers 32 --resume --continue-on-error
```

Ver `docs/preprocessing.es.md` para documentación detallada.

---

## 21. Limitaciones

- **Homología de secuencia**: solo se controlan duplicados exactos, no
  similitud. Usar CD-HIT/MMseqs2 para control más estricto.
- **Selección greedy**: no es globalmente óptima.
- **Backend de superficie**: con `none`, no hay métricas de forma/concavidad.
- **Incertidumbre de negativos**: un "negativo limpio" podría unir Zn en
  condiciones no capturadas en el PDB.

---

## 22. Resolución de problemas

### "Not enough matched pairs"

Aumenta `max_positive_query_batches` / `max_negative_query_batches`, relaja
`quality_profile`, o cambia a `surface_backend: none`.

### "All Zn query variants failed"

Verifica conexión a internet y que `requests` esté instalado. Reintenta con
`--resume`.

### "BiasScore exceeds maximum"

Expande el pool de candidatos, ajusta pesos de variables, relaja umbrales
SMD, o cambia a modo `nearest_neighbor`.

### "MSMS/APBS tool not found"

Usa `surface_backend: none` o instala las herramientas externas. Ver
`installation/README.md`.

### "RAM crece sin límite" / "El proceso fue matado por OOM"

**Causas más probables:**
- `max_in_flight` demasiado alto (muchos workers con mallas 3D simultáneas)
- `surface_backend: masif` con muchos workers (>32) sin suficiente RAM
- Fuga de memoria en librerías nativas (MSMS, PyMeshLab) tras muchos candidatos

**Soluciones (en orden):**
1. **Reduce `--max-in-flight`**: prueba con `--workers 8 --max-in-flight 16`
2. **Usa `surface_backend: none`**: sin malla 3D, ~5 MB por candidato
3. **Reduce buffers**: `--max-buffer-per-class 100`
4. **Recicla workers**: añade `max_tasks_per_child: 10` en la sección `parallel` del YAML
5. **Revisa `memory_usage.csv`**: la columna `parent_rss_gb` muestra si la RAM se estabiliza o crece

### "El disco temporal se llena"

El builder borra los archivos temporales de cada candidato al terminar.
Si se acumulan:
- Verifica que `keep_temp: false` en el YAML
- Si hay candidatos que fallan, sus temps se borran igual (salvo `--keep-temp-failures`)
- El parámetro `max_tmp_gb` (en `temporary_storage`) pausa workers si se supera el límite

### Revisar el log

`dataset_build_output/dataset_build.log` contiene todos los mensajes. Es
el primer archivo a inspeccionar ante problemas.

---

## Ver también

- `docs/preprocessing.es.md` - Documentación del pipeline de preprocesado.
- `configs/dataset/zinc_dataset.yaml` - Configuración de referencia comentada.
- `configs/preprocess/default.yaml` - Configuración de preprocesado.

---

*Versión del documento: nnaf-dataset-builder-v1. Última actualización: 2026-05-29.*
