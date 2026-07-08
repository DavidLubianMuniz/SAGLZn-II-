# Metodología de preprocesado Zn en NNAF

> **Nota:** Este documento describe la **Fase 2** del flujo de trabajo Zn
> de NNAF: preprocesado completo de proteínas ya seleccionadas.
>
> La **Fase 1** (seleccionar qué proteínas usar) la realiza el constructor de
> datasets. Consulta **[docs/dataset_builder.es.md](dataset_builder.es.md)**
> para la documentación oficial de construcción de datasets.
>
> El flujo recomendado es:
> 1. Ejecutar `build_zinc_dataset.py` para obtener `train.txt`, `val.txt`, `test.txt`.
> 2. Ejecutar `preprocess_data.py` sobre esas listas (este documento).

---

## Índice

- [1. Objetivo de este documento](#1-objetivo-de-este-documento)
- [2. ¿Qué problema estamos resolviendo?](#2-qué-problema-estamos-resolviendo)
- [3. ¿Por qué es difícil etiquetar?](#3-por-qué-es-difícil-etiquetar)
- [4. Identificadores de proteína y registros PDB](#4-identificadores-de-proteína-y-registros-pdb)
- [5. Construcción de la superficie](#5-construcción-de-la-superficie)
- [6. Características por vértice](#6-características-por-vértice)
- [7. Detección de átomos candidatos de Zn](#7-detección-de-átomos-candidatos-de-zn)
- [8. ¿Qué significa "coordinación"?](#8-qué-significa-coordinación)
- [9. Criterios de aceptación y rechazo de Zn](#9-criterios-de-aceptación-y-rechazo-de-zn)
- [10. Proyección de sitios Zn a la superficie](#10-proyección-de-sitios-zn-a-la-superficie)
  - [¿Qué significa "vértice de superficie más cercano"?](#qué-significa-vértice-de-superficie-más-cercano)
  - [¿Quién decide si la proyección es suficientemente cercana?](#quién-decide-si-la-proyección-es-suficientemente-cercana)
- [11. Distancia sobre la superficie](#11-distancia-sobre-la-superficie)
  - [Distancia euclídea](#distancia-euclídea)
  - [Distancia de superficie o geodésica](#distancia-de-superficie-o-geodésica)
- [12. Hard vertex label](#12-hard-vertex-label)
- [13. Ignore mask](#13-ignore-mask)
- [14. Soft vertex label](#14-soft-vertex-label)
- [15. Etiquetas de parche](#15-etiquetas-de-parche)
- [15.1 ¿Qué significa exactamente una predicción de parche?](#151-qué-significa-exactamente-una-predicción-de-parche)
- [16. Parches estilo MaSIF](#16-parches-estilo-masif)
- [17. Modos de selección de vértices del parche](#17-modos-de-selección-de-vértices-del-parche)
  - [17.1 `nearest`](#171-nearest)
  - [17.2 `random`](#172-random)
  - [17.3 `all`](#173-all)
- [18. Métricas de auditoría](#18-métricas-de-auditoría)
- [19. Métricas de sesgo](#19-métricas-de-sesgo)
- [19.1 Resúmenes globales del dataset y gráficas diagnósticas](#191-resúmenes-globales-del-dataset-y-gráficas-diagnósticas)
- [20. Métricas aproximadas de cavidades](#20-métricas-aproximadas-de-cavidades)
- [21. Formato de salida](#21-formato-de-salida)
  - [21.1 Archivos globales](#211-archivos-globales)
  - [21.2 Metadatos por proteína](#212-metadatos-por-proteína)
  - [21.3 `surface/`](#213-surface)
  - [21.4 `features/`](#214-features)
  - [21.5 `zinc/`](#215-zinc)
  - [21.6 `patches/`](#216-patches)
  - [21.7 `stats/`](#217-stats)
  - [21.8 ¿Qué significa una predicción de parche?](#218-qué-significa-una-predicción-de-parche)
- [22. Ejecución del pipeline](#22-ejecución-del-pipeline)
- [22.1 Preprocesado en paralelo](#221-preprocesado-en-paralelo)
- [23. Validación](#23-validación)
- [24. Limitaciones actuales y TODOs](#24-limitaciones-actuales-y-todos)
- [25. Interpretación práctica](#25-interpretación-práctica)
- [Apéndice. Características Zn de superficie v2 opcionales](#apendice-caracteristicas-zn-de-superficie-v2-opcionales)
  - [Lewis estricto](#lewis-estricto)
  - [Proyección de AAindex](#proyeccion-de-aaindex)
  - [Compactación C-alpha y constelaciones CHED](#compactacion-c-alpha-y-constelaciones-ched)
  - [Uso](#uso)
  - [Por qué el visor PLY muestra muchos campos](#por-que-el-visor-ply-muestra-muchos-campos)
  - [Qué canales conviene usar primero](#que-canales-conviene-usar-primero)

---

## 1. Objetivo de este documento

Este documento explica el pipeline de preprocesado usado en **NNAF** para tareas
de aprendizaje sobre superficies asociadas a unión de Zn. Está escrito pensando
en lectores con formación en informática. Algunos conceptos de química son
necesarios, pero se introducen gradualmente y sin asumir conocimientos
especializados previos.

El pipeline de preprocesado convierte una estructura de proteína en un conjunto
de archivos que después pueden usar los datasets, modelos, scripts de evaluación
y visualizadores. Para cada proteína, produce:

- una malla de superficie molecular;
- características por vértice;
- metadatos de sitios de unión de Zn;
- etiquetas hard, soft e ignore sobre los vértices de la superficie;
- parches de superficie estilo MaSIF;
- etiquetas a nivel de parche;
- informes de validación;
- estadísticas de auditoría del dataset para detectar posibles sesgos.

El punto de entrada principal es:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --config NNAF/configs/preprocess/default.yaml
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

`NNAF/configs/preprocess/default.yaml` esta comentado de forma intencional y
puede usarse como referencia rapida para entender el significado, valor por
defecto, riesgos y alternativas razonables de cada parametro del preprocesado.
Sus valores son puntos de partida conservadores. Deben validarse visualmente en
los PLYs y estadisticamente mediante los informes de auditoria antes de tratarlos
como configuracion experimental definitiva.

Los archivos de implementación más relevantes son:

- `src/preprocess/pipeline.py`: orquestación de alto nivel.
- `src/preprocess/config.py`: configuración del preprocesado.
- `src/preprocess/precompute.py`: creación de archivos precomputados listos para el modelo.
- `src/preprocess/io/pdb_io.py`: lectura de PDBs y manejo de listas de proteínas.
- `src/preprocess/io/pdb_download.py`: paso heredado de MaSIF para descarga/protonación de PDBs.
- `src/preprocess/io/writer.py`: escritura estable de outputs.
- `src/preprocess/surface/pdb_extract_and_triangulate.py`: extracción de cadenas, generación de superficie MSMS, features APBS/MaSIF y escritura PLY.
- `src/preprocess/surface/surface.py`: lectura de PLY y extracción de arrays de features.
- `src/preprocess/surface/mesh_utils.py`: grafo de malla, distancias, normales y utilidades de concavidad.
- `src/preprocess/labels/zinc_sites.py`: detección de Zn y filtrado de sitios.
- `src/preprocess/labels/labels.py`: construcción de etiquetas hard, soft e ignore por vértice.
- `src/preprocess/patches/patches.py`: construcción configurable de parches y etiquetas de parche.
- `src/preprocess/audit/metrics.py`: métricas de auditoría a nivel de proteína y dataset.
- `src/preprocess/audit/validation.py`: validación automática después del preprocesado.

---

## 2. ¿Qué problema estamos resolviendo-

El problema final de aprendizaje automático es detectar regiones de la superficie
de una proteína asociadas a la unión de Zn.

Una proteína es una cadena, o varias cadenas, de aminoácidos. Cada aminoácido
está formado por átomos. Un ion de Zn normalmente no se une a un aminoácido
entero como si fuese un único objeto. En su lugar, suele estar coordinado por
varios átomos, a menudo procedentes de varios aminoácidos cercanos.

Una imagen simplificada sería:

```text
residuos de proteína  ->  átomos que pueden coordinar Zn  ->  sitio de unión de Zn
```

Por ejemplo, un sitio de Zn puede involucrar átomos de varios residuos como
histidina, cisteína, aspartato o glutamato. En el código y en la documentación,
estos residuos a veces se abrevian como **CHED**:

- `CYS`: cisteína;
- `HIS`: histidina;
- `ASP`: aspartato;
- `GLU`: glutamato.

Estos residuos se prefieren porque suelen contener átomos capaces de interactuar
con iones metálicos como el Zn. De forma intuitiva, el Zn tiene carga positiva y
tiende a estabilizarse mediante átomos cercanos que pueden aportar densidad
electrónica, comúnmente átomos de nitrógeno (`N`), oxígeno (`O`) o azufre (`S`).

Esto es importante porque el modelo **no** opera directamente sobre aminoácidos
ni sobre átomos. Opera sobre una **malla de superficie**.

---

## 3. ¿Por qué es difícil etiquetar-

El archivo PDB proporciona coordenadas atómicas. Sin embargo, el modelo ve una
superficie triangulada. Una malla de superficie está formada por:

- vértices: puntos sobre la superficie molecular;
- caras: triángulos que conectan vértices;
- características: valores numéricos asociados a cada vértice.

No existe una correspondencia exacta uno-a-uno:

```text
un aminoácido != un vértice de superficie
un sitio Zn   != un vértice de superficie
```

Un único residuo puede estar representado por varios vértices de superficie. Un
sitio de unión de Zn puede involucrar varios residuos. Por tanto, un sitio de Zn
normalmente debería corresponderse con una **pequeña región de la superficie**,
no con un único vértice.

Un modelo mental útil es:

```text
sitio Zn atómico
     |
     v
átomos coordinantes cercanos
     |
     v
posiciones proyectadas sobre la malla de superficie
     |
     v
vértices de superficie cercanos marcados como positivos o inciertos
```

La dificultad principal consiste en decidir qué vértices de la superficie deben
etiquetarse como positivos. Un vértice muy cercano a la proyección del sitio
debería ser un positivo claro. Un vértice lejano debería ser negativo. Los
vértices alrededor de la frontera son inciertos.

Por este motivo, NNAF guarda tres tipos de etiquetas:

1. **hard label**: etiqueta binaria estricta;
2. **soft label**: etiqueta continua similar a una confianza;
3. **ignore mask**: máscara para vértices ambiguos.

---

## 4. Identificadores de proteína y registros PDB

Las proteínas se identifican con cadenas como `1ABC_A`, donde:

- `1ABC` es el identificador PDB;
- `A` es la cadena seleccionada.

Si no se proporciona cadena, el paso de triangulación de MaSIF utiliza todas las
cadenas proteicas encontradas en la estructura.

El pipeline lee registros PDB de ancho fijo:

- `ATOM`: átomos estándar de proteína;
- `HETATM`: átomos o moléculas no estándar, incluyendo iones metálicos como Zn.

Se ignoran localizaciones alternativas distintas de blanco o `A`. Los átomos de
hidrógeno se ignoran al recopilar átomos pesados de proteína. En este documento,
un **átomo pesado** significa cualquier átomo que no sea hidrógeno.

---

## 5. Construcción de la superficie

El backend de superficie por defecto es `masif`. Mantiene la lógica de
preprocesado de MaSIF dentro de `src/preprocess/masif/`.

El pipeline real de superficie molecular realiza:

1. extracción de cadenas;
2. generación de superficie solvent-excluded usando MSMS;
3. regularización de la malla usando PyMeshLab;
4. asignación de features estilo MaSIF;
5. escritura de PLY.

Las herramientas externas necesarias para superficies reales incluyen MSMS,
APBS, pdb2pqr, multivalue y una herramienta de protonación compatible con
reduce. Si faltan estas herramientas, el pipeline debe lanzar un error claro.

La opción `surface.backend: synthetic` existe solo para smoke checks y CI. No
genera una superficie molecular biológicamente significativa.

---

## 6. Características por vértice

La matriz estable de características por vértice es:

```text
[shape_index, ddc, hbond, charge, hphob]
```

Estos valores se guardan en:

```text
features/feature_matrix.npy
features/feature_names.json
```

El significado intuitivo de las características es:

| Característica | Intuición |
|---|---|
| `shape_index` | Forma local de la superficie: si la región se parece más a una protuberancia, una silla de montar o una cavidad. |
| `ddc` | Proxy geométrico derivado de curvatura dependiente de distancia. |
| `hbond` | Tendencia de la región local a participar en enlaces de hidrógeno. |
| `charge` | Potencial electrostático o valor relacionado con carga. |
| `hphob` | Hidrofobicidad, aproximadamente cuánto evita el agua la región local. |

El código futuro de modelos debería leer los nombres de las features en vez de
asumir un orden oculto de columnas.

---

## 7. Detección de átomos candidatos de Zn

Un candidato de Zn es un registro `HETATM` que cumple al menos una de estas
condiciones:

- el nombre del residuo es `ZN`;
- el elemento es `ZN`;
- el nombre del átomo es `ZN`.

No todo Zn en un archivo PDB debería convertirse automáticamente en una señal
positiva de entrenamiento. Algunos Zn pueden estar mal resueltos, débilmente
conectados a la cadena proteica seleccionada, coordinados principalmente por
moléculas no proteicas, o no ser útiles para esta tarea.

Por tanto, los candidatos de Zn se filtran antes de crear etiquetas de
superficie.

Cada candidato, aceptado o rechazado, se escribe en:

```text
zinc/zinc_sites.json
```

Esto es importante porque permite auditar posteriormente el preprocesado. Un
sitio rechazado debe tener una razón de rechazo clara.

---

## 8. ¿Qué significa "coordinación"?

Un ion de Zn se considera coordinado cuando tiene átomos cercanos capaces de
estabilizarlo. En este preprocesado, un **átomo coordinante** es un átomo pesado
de la proteína cercano al Zn, normalmente dentro de `zinc.coordination_distance`.

Por defecto, el pipeline presta especial atención a átomos con elementos:

```text
N, O, S
```

porque los átomos de nitrógeno, oxígeno y azufre participan con frecuencia en
entornos de unión a metales.

El pipeline también registra si los residuos coordinantes pertenecen al conjunto
CHED:

```text
CYS, HIS, ASP, GLU
```

Estos residuos no son automáticamente los únicos ligandos posibles de Zn, pero
son biológicamente plausibles y útiles para auditoría.

Un ejemplo simple:

```text
átomo Zn
  |
  |-- átomo N cercano de HIS
  |-- átomo S cercano de CYS
  |-- átomo O cercano de ASP
```

En este caso, es más probable que el candidato de Zn corresponda a un sitio real
de coordinación proteica que un Zn flotando cerca de la superficie con muy pocos
contactos proteicos.

---

## 9. Criterios de aceptación y rechazo de Zn

Los criterios configurables están definidos en la sección `zinc` del YAML:

- `min_occupancy`;
- `missing_occupancy_policy`;
- `nearby_protein_distance`;
- `coordination_distance`;
- `min_coordinating_residues`;
- `min_coordinating_atoms`;
- `donor_elements`;
- `preferred_residues`;
- `require_donor_atom`;
- `chain_policy`;
- `reject_interchain_sites`;
- `site_confidence_min`.

Conceptualmente, el pipeline pregunta:

1. ¿Este átomo es realmente Zn-
2. ¿La ocupancia es aceptable-
3. ¿Está cerca de la cadena proteica seleccionada-
4. ¿Hay suficientes átomos de proteína cercanos?
5. ¿Hay suficientes átomos donadores plausibles cercanos?
6. ¿Hay suficientes residuos cercanos?
7. ¿Viola la política de cadenas configurada-
8. ¿La confianza del sitio es suficientemente alta-

La puntuación de confianza no pretende ser una verdad cristalográfica. Es una
heurística transparente usada como metadato y, opcionalmente, para escalar las
soft labels.

Una forma útil de interpretarla es:

```text
site_confidence = cuánta evidencia tiene este candidato de Zn de ser un sitio asociado a proteína real
```

---

## 10. Proyección de sitios Zn a la superficie

El sitio Zn está definido en coordenadas atómicas, pero el modelo trabaja sobre
la malla de superficie. Por tanto, el sitio debe mapearse a vértices de la
superficie.

La proyección principal usada para las etiquetas **no** es el ion Zn en sí. El
pipeline proyecta principalmente los **átomos coordinantes**: los átomos de la
proteína que están cerca del Zn y son químicamente plausibles para estabilizarlo.
Estos átomos forman parte de la proteína o están muy cerca de su superficie, por
lo que suelen proporcionar una relación más significativa entre el sitio atómico
y la malla que la coordenada del metal por sí sola.

Para cada sitio Zn aceptado:

1. se buscan sus átomos coordinantes;
2. para cada átomo coordinante, se busca el vértice de superficie más cercano;
3. se conserva ese vértice como semilla proyectada si la proyección es aceptable;
4. se juntan todos los vértices proyectados aceptados en un conjunto de semillas.

Este conjunto de semillas se denota:

$$
S_{\mathrm{site}}
$$

donde cada elemento de $S_{\mathrm{site}}$ es un vértice de superficie asociado a
un átomo coordinante.

Diagrama simplificado:

```text
átomo coordinante 1  ---> vértice de superficie más cercano s1
átomo coordinante 2  ---> vértice de superficie más cercano s2
átomo coordinante 3  ---> vértice de superficie más cercano s3

S_site = {s1, s2, s3}
```

La coordenada del Zn todavía puede usarse como componente auxiliar de distancia,
por ejemplo para guardar `distance_to_nearest_zn.npy` o `score_Zn`. Sin embargo,
las semillas de superficie por defecto deberían venir de los átomos coordinantes
y no únicamente del ion Zn.

### ¿Qué significa "vértice de superficie más cercano"?

Para un átomo con coordenada $a$ y una malla de superficie con vértices $V$, el
vértice de superficie más cercano es:

$$
s(a) = \arg\min_{v \in V} \|v-a\|_2
$$

Esto es una búsqueda de vecino más cercano en espacio euclídeo 3D. La proyección
no requiere que el átomo caiga exactamente sobre un vértice. De hecho, casi nunca
lo hará. En su lugar, se usa el vértice disponible más cercano como
representante discreto de superficie para ese átomo.

### ¿Quién decide si la proyección es suficientemente cercana-

Hay dos distancias distintas que no deben confundirse:

1. **Distancia de proyección**: distancia desde un átomo coordinante hasta su
   vértice de superficie más cercano.
2. **Radio de etiqueta**: distancia desde una semilla proyectada hasta otros
   vértices de la superficie al crear etiquetas hard, soft e ignore.

La distancia de proyección es un valor de control de calidad. Si un átomo
coordinante está demasiado lejos de la superficie, su semilla proyectada puede no
ser fiable. Esto puede comprobarse con un umbral configurable como:

```yaml
labels:
  max_seed_projection_distance: 2.0
```

o un campo equivalente. Si la distancia es mayor que este umbral, la semilla
debe rechazarse o al menos marcarse en `zinc_sites.json`.

El radio de etiqueta es distinto. Una vez aceptada una semilla,
`labels.hard_radius` y `labels.ignore_radius` deciden hasta qué distancia
alrededor de esa semilla se marca la superficie como positiva o ambigua.

Las distancias de proyección y los identificadores de vértices semilla se guardan
en `zinc_sites.json` para poder auditar esta decisión más adelante.

---

## 11. Distancia sobre la superficie

Al decidir si un vértice está cerca de un sitio Zn, hay dos tipos posibles de
distancia:

### Distancia euclídea

Es la distancia 3D en línea recta:

$$
d_{\mathrm{euclidean}}(a,b) = \|a-b\|_2
$$

Es rápida y simple. Sin embargo, puede ser engañosa en bolsillos o cavidades,
porque dos puntos pueden estar cerca en 3D pero separados por la geometría de la
superficie.

### Distancia de superficie o geodésica

Es la distancia recorrida sobre la malla de superficie. Respeta mejor la
superficie molecular.

Para labels y parches, se prefiere la distancia geodésica cuando está
disponible. La distancia euclídea solo se usa como fallback documentado.

---

## 12. Hard vertex label

La hard label es la etiqueta binaria estricta. Marca los vértices que son
positivos claros.

Para un vértice de superficie $v$:

$$
y_{\mathrm{hard}}(v) =
\mathbf{1}\left[
d_{\mathrm{surface}}(v, S_{\mathrm{site}}) \le r_{\mathrm{pos}}
\right]
$$

donde:

- $v$ es un vértice de superficie;
- $S_{\mathrm{site}}$ es el conjunto de vértices semilla proyectados del sitio;
- $d_{\mathrm{surface}}$ es la distancia sobre la superficie;
- $r_{\mathrm{pos}}$ es el radio positivo definido en `labels.hard_radius`;
- $\mathbf{1}[\cdot]$ vale 1 si la condición se cumple, y 0 en caso contrario.

En palabras:

> Un vértice es hard positive si está suficientemente cerca del sitio Zn
> proyectado sobre la superficie.

Esta etiqueta es útil para evaluación binaria estricta.

---

## 13. Ignore mask

Una frontera dura puede ser demasiado brusca. Por ejemplo, un vértice a distancia
1.99 Å podría etiquetarse como positivo mientras que otro a 2.01 Å se etiqueta
como negativo. Esto suele ser demasiado estricto en un problema de proyección a
malla.

La ignore mask define una banda incierta alrededor de la región positiva:

$$
\mathrm{ignore}(v) =
\mathbf{1}\left[
r_{\mathrm{pos}} < d_{\mathrm{surface}}(v, S_{\mathrm{site}})
\le r_{\mathrm{ignore}}
\right]
$$

donde $r_{\mathrm{ignore}}$ es mayor que $r_{\mathrm{pos}}$.

En palabras:

- dentro de $r_{\mathrm{pos}}$: positivo claro;
- entre $r_{\mathrm{pos}}$ y $r_{\mathrm{ignore}}$: ambiguo;
- fuera de $r_{\mathrm{ignore}}$: negativo claro.

Los positivos hard tienen prioridad. Por tanto, si:

$$
y_{\mathrm{hard}}(v)=1
$$

entonces el vértice no se ignora.

La ignore mask es útil porque evita tratar vértices fronterizos inciertos como
negativos seguros.

---

## 14. Soft vertex label

La soft label es un valor continuo entre 0 y 1. Expresa incertidumbre espacial.

La soft label principal basada en superficie es:

$$
y_{\mathrm{soft}}(v) =
\max_{s \in S_{\mathrm{site}}}
\exp\left(
-\frac{d_{\mathrm{surface}}(v,s)^2}{2\sigma^2}
\right)
$$

donde:

- $s$ es un vértice semilla del sitio;
- $\sigma$ controla lo rápido que disminuye el score con la distancia;
- los vértices cercanos reciben valores próximos a 1;
- los vértices lejanos reciben valores próximos a 0.

Se comporta como una colina suave centrada en la proyección del sitio de
coordinación.

Interpretación simplificada:

| Posición del vértice | Hard label | Ignore mask | Soft label |
|---|---:|---:|---:|
| Muy cerca del sitio | 1 | 0 | cerca de 1 |
| Cerca de la frontera | 0 o 1 | quizá 1 | intermedio |
| Lejos del sitio | 0 | 0 | cerca de 0 |

La implementación también guarda componentes opcionales basadas en distancias
euclídeas al Zn más cercano y al átomo coordinante más cercano:

$$
\mathrm{score}_{\mathrm{Zn}}(v) =
\exp\left(
-\frac{d(v, \mathrm{nearest\ Zn})^2}{2\sigma_{\mathrm{Zn}}^2}
\right)
$$

$$
\mathrm{score}_{\mathrm{coord}}(v) =
\exp\left(
-\frac{d(v, \mathrm{nearest\ coordinating\ atom})^2}
{2\sigma_{\mathrm{coord}}^2}
\right)
$$

$$
\mathrm{score}_{\mathrm{geo}}(v) =
\exp\left(
-\frac{d_{\mathrm{surface}}(v, \mathrm{nearest\ seed})^2}
{2\sigma_{\mathrm{geo}}^2}
\right)
$$

Para cada sitio, el score soft final puede escalarse por `site_confidence`. Si
hay varios sitios Zn aceptados, se guarda el máximo score entre sitios.

La soft label puede usarse para:

- visualizar incertidumbre;
- evaluación más tolerante;
- etiquetas soft de parche;
- pérdidas auxiliares opcionales durante entrenamiento.

La hard label sigue siendo la referencia binaria estricta.

---

## 15. Etiquetas de parche

El modelo puede operar sobre parches en vez de operar directamente sobre
vértices individuales. Un parche es un vecindario local alrededor de un vértice
central.

En el contrato de NNAF, el parche de la fila `i` está centrado en el vértice
`i`. Esto se guarda explícitamente en `patches/patch_center_vertex_ids.npy`,
aunque también pueda deducirse del índice de fila.

Como un parche puede contener muchos vértices, hay varias formas razonables de
definir si el parche es positivo. NNAF guarda varias definiciones en vez de
ocultar una única elección.

El pipeline escribe:

- `patch_label_hard_any`: positivo si algún vértice del parche es hard-positive;
- `patch_label_hard_center`: positivo si el vértice central del parche es hard-positive;
- `patch_label_soft_max`: máximo soft label dentro del parche;
- `patch_label_soft_mean_topq`: media de los top `q` soft labels del parche;
- `patch_positive_fraction`: fracción de vértices hard-positive en el parche.

La etiqueta soft máxima del parche es:

$$
y_{\mathrm{patch,soft}}(P) =
\max_{v \in P} y_{\mathrm{soft}}(v)
$$

donde $P$ es un parche y $v$ recorre los vértices dentro de ese parche.

¿Por qué varias etiquetas de parche-

- `center` es conservadora: pregunta si el centro del parche es positivo.
- `any` es sensible: se vuelve positiva si el parche toca el sitio.
- Las etiquetas soft preservan incertidumbre y son útiles para análisis.

---


## 15.1 ¿Qué significa exactamente una predicción de parche?

Un parche estilo MaSIF está centrado en un vértice de la superficie, pero contiene
varios vértices vecinos. Por tanto, una predicción del modelo para un parche no
es automáticamente una predicción para todos los vértices que forman parte de ese
parche.

Conviene distinguir tres objetos:

1. **Centro del parche**: el vértice que define el parche.
2. **Soporte del parche**: el conjunto de vértices vecinos incluidos en el parche.
3. **Score del parche**: la salida del modelo para el parche completo.

Conceptualmente:

$$
P_i = \{v_i\} \cup \text{vecinos}(v_i)
$$

donde $v_i$ es el vértice central y $P_i$ es el parche centrado en él. El modelo
produce un único score:

$$
\hat{y}_{\mathrm{patch}}(P_i)
$$

La interpretación depende de cómo se defina la etiqueta del parche:

- Si se usa `patch_label_hard_center`, el score se interpreta como evidencia de
  que el **vértice central** pertenece a la región relacionada con Zn.
- Si se usa `patch_label_hard_any`, el score significa que el **parche contiene
  al menos un vértice positivo**, pero no necesariamente que el vértice central
  sea positivo.
- Si se usa una etiqueta suave de parche, el score representa hasta qué punto el
  parche se solapa o se acerca a una región relacionada con Zn.

Para evaluar y visualizar a nivel de vértice, los scores de parche deben
convertirse de nuevo en scores por vértice. Hay dos interpretaciones habituales:

1. **Asignación al centro**: asignar el score del parche solo a su vértice central.

$$
\hat{y}_{\mathrm{vertex}}(v_i) = \hat{y}_{\mathrm{patch}}(P_i)
$$

2. **Vertex pooling**: agregar todos los scores de los parches que contienen un
   vértice dado.

$$
\hat{y}_{\mathrm{vertex}}(v) =
\mathrm{Pool}\left(\{\hat{y}_{\mathrm{patch}}(P_i) : v \in P_i\}\right)
$$

La segunda opción suaviza errores aislados, pero también puede diluir verdaderos
positivos si los parches son grandes. Por eso, el output del preprocesado guarda
explícitamente el vértice central de cada parche, los vértices que contiene cada
parche, las máscaras y las distancias. Los archivos `patch_center_vertex_ids.npy`,
`patch_indices.npy`, `patch_mask.npy` y `patch_distances.npy` permiten usar tanto
asignación al centro como vertex pooling, incluyendo pooling ponderado por distancia.

## 16. Parches estilo MaSIF

Los métodos estilo MaSIF usan parches locales de superficie. Conceptualmente, un
parche es:

```text
todos los vértices alrededor de un vértice central dentro de un radio de superficie
```

El radio suele medirse sobre la superficie, no en línea recta 3D. Esto importa
porque las proteínas tienen bolsillos, cavidades y superficies curvas.

Sin embargo, la implementación original también puede limitar el número de
vértices de un parche. Históricamente, este límite era a menudo de 200 vértices.
NNAF hace que esto sea explícito y configurable.

Los parámetros relevantes de configuración son:

- `patches.radius`;
- `patches.max_vertices`;
- `patches.vertex_selection_mode`;
- `patches.distance_type`;
- `patches.random_seed`;
- `patches.store_distances`.

---

## 17. Modos de selección de vértices del parche

Cuando más de `K = patches.max_vertices` vértices caen dentro del radio del
parche, NNAF puede elegir qué vértices conservar de tres formas.

### 17.1 `nearest`

Conserva los `K` vértices más cercanos al centro del parche.

Es determinista y preserva localidad. Es el default más seguro cuando el objetivo
es predicción local sobre superficie.

```text
el radio del parche contiene 350 vértices
max_vertices = 200
nearest conserva los 200 vértices más cercanos
```

### 17.2 `random`

Muestrea aleatoriamente `K` vértices dentro del radio del parche, usando una
semilla reproducible.

Puede ser útil como experimento o data augmentation, pero conceptualmente es
menos determinista. Puede preservar información de la parte externa del parche,
pero también puede descartar vértices cercanos importantes.

### 17.3 `all`

Conserva todos los vértices dentro del radio del parche. No se aplica ningún
límite.

Es la interpretación más cercana a un parche puramente definido por radio. Puede
ser computacionalmente caro y produce tamaños de parche variables.

Se guardan los siguientes arrays para que la construcción de parches sea
auditable:

- `patch_size`;
- `patch_effective_radius`;
- `patch_was_truncated`;
- `pre_truncation_patch_size`;
- `patch_distances`.

Estos archivos permiten responder preguntas como:

- ¿Cuántos parches fueron truncados-
- ¿Qué radio efectivo se usó tras el truncado-
- ¿Los parches positivos se truncan más a menudo que los negativos-
- ¿El límite de 200 vértices cambia el dataset-

---

## 18. Métricas de auditoría

Cada proteína recibe:

```text
stats/protein_summary.json
```

La raíz del dataset recibe:

```text
dataset_summary.csv
dataset_group_summary.csv
```

Si existen splits, el pipeline también produce:

```text
dataset_summary_by_split.csv
```

`dataset_group_summary.csv` resume proteínas positivas, negativas y grupos
split + label cuando existe split. Para cada variable numérica incluye count,
media, desviación típica, mediana, cuartiles, mínimo, máximo e IQR.

Estos resúmenes incluyen métricas de tamaño, malla, parches, Zn, features y
labels.

Ejemplos:

### Densidad de malla

$$
\mathrm{density} =
\frac{n_{\mathrm{vertices}}}{\mathrm{surface\ area}}
$$

Mide cuántos vértices de malla existen por unidad de área de superficie.

### Fracción de vértices positivos

$$
\mathrm{positive\ fraction} =
\frac{n_{\mathrm{positive\ vertices}}}{n_{\mathrm{vertices}}}
$$

Indica lo rara que es la clase positiva en la superficie.

Estas métricas son importantes porque las etiquetas de unión de Zn suelen ser
muy escasas. La mayoría de vértices son negativos.

---

## 19. Métricas de sesgo

El modelo puede parecer funcionar por una razón equivocada. Por ejemplo, podría
aprender un atajo del dataset como:

```text
proteína grande -> probablemente positiva
proteína pequeña -> probablemente negativa
```

o:

```text
cavidad profunda -> probablemente Zn
superficie plana -> probablemente no Zn
```

Esto sería un problema si el objetivo es detectar química de unión de Zn y no
explotar artefactos del dataset.

El archivo `dataset_bias_report.md` compara proteínas positivas y negativas de
forma global y dentro de los splits disponibles.

El archivo `dataset_audit_report.md` es el informe principal estable del
preprocesado. Para que el nombre sea más explícito, el mismo contenido también
se escribe como `dataset_preprocessing_report.md`. El informe añade resumen
ejecutivo, estado de ejecución, composición por split/etiqueta, glosario de
métricas, separación explícita entre métricas pre-label y derivadas de la
etiqueta, tablas de outliers, figuras SVG incrustadas, resúmenes numéricos bajo
cada figura, interpretación específica de concavidad, baseline opcional de
atajos globales y recomendaciones prácticas. Si el dataset se creó con
`scripts/dataset/build_zinc_dataset.py`, el informe enlaza artefactos de
selección cuando están disponibles.

El informe se genera con un renderizador Markdown compartido. Todas las tablas
escapan `|`, barras invertidas y saltos de línea dentro de las celdas, de modo
que razones de rechazo largas, anotaciones compuestas o listas no rompen el
renderizado. Después de generar el informe se escribe un archivo hermano
`dataset_audit_report.md.validation.txt`; contiene `OK` o avisos sobre tablas
rotas, figuras inexistentes o enlaces del índice que no apuntan a una sección
real.

El informe distingue dos fases:

- **Constructor del dataset**: decide qué proteínas entran. En modo PDB-only
  puede no conocer todavía las etiquetas finales de superficie, etiquetas de
  parche, características de concavidad o `positive_patch_fraction`. Esas
  métricas se marcan como no disponibles en lugar de inferirse.
- **Auditoría tras el preprocesado final**: se ejecuta después de generar
  superficies, características, etiquetas Zn y parches. Aquí sí se interpretan
  `positive_patch_fraction`, `positive_vertex_fraction_hard`, resúmenes de soft
  labels, concavidad y distribuciones de características.

Para cada figura incluida en el informe, NNAF escribe una tabla compacta con:

- n;
- media;
- desviación típica;
- mediana;
- q25 y q75;
- IQR;
- mínimo y máximo;
- número y fracción de outliers por regla IQR;
- skewness.

Las versiones completas de estas tablas quedan en `stats/figure_summaries/`.
Las tablas estadísticas de comparación positivo/negativo también reportan:

- diferencia de medias;
- ratio de medias;
- Cohen's d;
- Cliff's delta;
- p-valor Mann-Whitney U, si SciPy está disponible;
- p-valor Kolmogorov-Smirnov, si SciPy está disponible.

El objetivo es detectar atajos como:

- proteínas positivas más grandes;
- proteínas positivas con más vértices;
- proteínas positivas con mallas más densas;
- proteínas positivas con más parches truncados;
- proteínas positivas más cóncavas o con más apariencia de bolsillo.

Estas métricas no demuestran causalidad, pero identifican riesgos que deben
revisarse antes de interpretar el rendimiento del modelo.

El informe incluye explicaciones dedicadas para las estadísticas principales de
sesgo.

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

`SMD` y `BiasScore` deben interpretarse sobre todo en variables pre-label. Las
variables derivadas de etiqueta se muestran por transparencia, pero se espera
que difieran entre positivas y negativas por construcción.

Para proteínas positivas, la auditoría final también reporta:

$$
positive\_patch\_fraction_i =
\frac{n_{positive\_patches,i}}
{n_{patches,i}}
$$

y:

$$
positive\_vertex\_fraction_i =
\frac{n_{positive\_vertices,i}}
{n_{vertices,i}}
$$

En Zn, ambos valores deberían ser bajos porque los sitios de unión suelen ser
regiones localizadas, no etiquetas de proteína completa. Valores muy grandes
deben revisarse visualmente en el visor PLY y en `zinc/zinc_sites.json`.

---


## 19.1 Resúmenes globales del dataset y gráficas diagnósticas

Los informes por proteína son útiles para depurar casos concretos, pero no bastan
para detectar sesgos sistemáticos. El pipeline de preprocesado genera resúmenes a
nivel de dataset, agrupando proteínas por split y por etiqueta binaria.

`dataset_group_summary.csv` resume:

- proteínas positivas;
- proteínas negativas;
- positivas de train y negativas de train, si existe split;
- positivas de test y negativas de test, si existe split.

Para cada grupo se calculan count, media, desviación típica, mediana, cuartiles,
rango intercuartílico, mínimo y máximo. Algunas variables importantes son:

- número de átomos, residuos, cadenas, vértices, caras y parches;
- área de superficie y densidad de malla;
- tamaño de parche, radio efectivo y fracción de parches truncados;
- cobertura por vértice, es decir, cuántos parches contienen cada vértice;
- fracción de vértices positivos y de parches positivos;
- distribuciones de características como charge, hbond, hphob, shape index y DDC;
- métricas aproximadas de concavidad o cavidad.

El objetivo es responder preguntas como:

- ¿Las proteínas positivas son sistemáticamente más grandes que las negativas-
- ¿Las proteínas positivas tienen más vértices o mallas más densas-
- ¿Las proteínas positivas contienen más zonas cóncavas o tipo bolsillo-
- ¿Los parches de proteínas positivas se truncan más a menudo por `max_vertices`-
- ¿El split train/test está equilibrado respecto a estas variables implícitas-

El pipeline exporta las figuras finales de preprocesado como `.svg` por defecto
cuando `matplotlib` está disponible. Se usa SVG porque escala bien en documentos
académicos y evita guardar la misma gráfica dos veces en PNG/SVG. La salida PNG
puede activarse explícitamente en el YAML para depuración, pero por defecto está
desactivada.

Algunas gráficas útiles son:

- boxplots o violin plots comparando proteínas positivas y negativas;
- histogramas de cada característica para comprobar que se generan valores razonables;
- diagramas de dispersión, por ejemplo `n_vertices` frente a fracción de parches positivos;
- mapas de correlación entre variables globales;
- barras agrupadas para fracciones de vértices y parches positivos;
- curvas ECDF para variables de tamaño cuando las distribuciones son muy asimétricas.

El informe evita duplicación innecesaria: proteínas positivas y negativas se
muestran en la misma figura cuando es posible, y train/validation/test se
combinan en una gráfica split+etiqueta cuando sigue siendo legible.

El informe final de preprocesado espera, cuando existen las columnas
correspondientes, figuras para:

- dispersión de etiquetas: `positive_patch_fraction`,
  `positive_vertex_fraction_hard`, `n_positive_patches`,
  `n_positive_vertices_hard` y resúmenes de soft labels;
- concavidad: `mean_concavity`, `max_concavity` y
  `fraction_vertices_high_concavity` por etiqueta y por split;
- características de superficie: charge, hbond, hphob, shape index y DDC,
  globalmente y agrupadas por etiqueta/split cuando sea posible;
- tamaño y malla: vértices, residuos, cadenas, área superficial y
  `n_vertices` frente a `surface_area`;
- geometría de parches: tamaño de parche, radio efectivo, fracción de truncado
  y cobertura de vértices;
- correlaciones: un mapa restringido a métricas pre-label y otro de auditoría
  que puede incluir métricas derivadas de etiqueta.

Estas figuras no forman parte de la entrada del modelo. Son artefactos de auditoría
para detectar atajos antes del entrenamiento. Si un clasificador sencillo usando
solo metadatos globales como tamaño, área, densidad de malla o score de cavidad
puede separar proteínas positivas y negativas, entonces la tarea puede contener
un sesgo de dataset que debe reportarse y controlarse. Si una figura no puede
generarse, el preprocesado continúa y el warning queda registrado en
`figures/figure_warnings.json` y `figure_warnings.json`.

## 20. Métricas aproximadas de cavidades

Una preocupación es que los sitios Zn aparezcan con frecuencia dentro de
bolsillos o cavidades profundas. Si el modelo solo aprende a detectar cavidades,
puede funcionar bien en algunos casos pero fallar en regiones de unión de Zn más
planas.

Por ello, NNAF calcula métricas aproximadas relacionadas con cavidades.

El primer proxy interno es la concavidad local:

$$
C(v) =
\frac{1}{|N(v)|}
\sum_{u \in N(v)}
(u-v) \cdot n_v
$$

donde:

- $v$ es el vértice evaluado;
- $N(v)$ es su vecindario de una arista en la malla;
- $u$ es un vértice vecino;
- $n_v$ es el vector normal en $v$;
- $\cdot$ es el producto escalar.

Intuitivamente, esto mide si los vértices vecinos tienden a estar en la dirección
de la normal o en contra de ella. Dependiendo de la orientación de las normales,
esto puede indicar si la superficie local se comporta como una protuberancia o
como una cavidad.

El signo debe interpretarse de forma consistente dentro de un dataset. El valor
absoluto y las comparaciones relativas suelen ser más útiles que el signo bruto.

Los agregados incluyen:

- concavidad media;
- concavidad máxima;
- fracción de vértices de alta concavidad;
- concavidad cerca de Zn.

Esto no es un detector completo de pockets. Es un proxy ligero útil para
auditoría del dataset. Más adelante se pueden añadir opciones más avanzadas,
como profundidad respecto a la convex hull o integración con fpocket.

---

## 21. Formato de salida

El contrato estable de salida es:

```text
output_root/
  dataset_summary.csv
  dataset_group_summary.csv
  dataset_summary_by_split.csv
  dataset_bias_report.md
  dataset_audit_report.md
  dataset_preprocessing_report.md
  validation_summary.json
  preprocessing_status.csv
  preprocessing_status.json
  preprocessing_run_summary.json
  figure_warnings.json
  figures/
    *.svg
    figure_warnings.json
  stats/
    figure_summaries/
      *.csv
  logs/
    protein_id.log
  protein_id/
    metadata.json
    surface/
      surface.ply
      source.pdb
      vertices.npy
      faces.npy
      normals.npy
    features/
      feature_matrix.npy
      feature_names.json
      charge.npy
      hbond.npy
      hphob.npy
      shape_index.npy
      ddc.npy
    zinc/
      zinc_sites.json
      vertex_label_hard.npy
      vertex_label_soft.npy
      vertex_label_ignore.npy
      nearest_site_id.npy
      distance_to_nearest_zn.npy
      distance_to_nearest_coord_atom.npy
      label_components.npz
    patches/
      patch_center_vertex_ids.npy
      patch_indices.npy
      patch_mask.npy
      patch_distances.npy
      patch_rho.npy
      patch_theta.npy
      patch_size.npy
      patch_effective_radius.npy
      patch_was_truncated.npy
      pre_truncation_patch_size.npy
      patch_labels.npz
    stats/
      protein_summary.json
      validation_report.json
```

La idea más importante es que todo output debe ser auditable. Un usuario futuro
debe poder responder:

- ¿De dónde salió esta etiqueta-
- ¿Qué sitios Zn fueron aceptados-
- ¿Qué sitios Zn fueron rechazados-
- ¿Cuántos vértices se marcaron como positivos-
- ¿Qué tamaño tenían los parches-
- ¿Se aplicó el límite de vértices por parche-
- ¿Las proteínas positivas y negativas difieren en geometría global-

### 21.1 Archivos globales

| Ruta | Contenido | Shape / dtype | Uso |
|---|---|---|---|
| `dataset_summary.csv` | Una fila por proteína procesada con métricas de tamaño, malla, características, Zn, parches, etiquetas y concavidad. | Tabla CSV; las columnas numéricas son escalares. | Tabla principal de auditoría del dataset y base para análisis de sesgos. |
| `dataset_group_summary.csv` | Resúmenes agregados por positivo/negativo y por split + etiqueta cuando existe split. | CSV con `count`, `mean`, `std`, `median`, `q25`, `q75`, `min`, `max`, `IQR`. | Detectar diferencias globales, por ejemplo proteínas positivas más grandes o más cóncavas. |
| `dataset_summary_by_split.csv` | Medias y desviaciones por split cuando hay metadatos de split. | CSV opcional. | Comprobar desequilibrios train/validation/test. |
| `dataset_bias_report.md` | Informe estadístico comparando grupos positivo/negativo globalmente y dentro de cada split. | Markdown con tamaños de efecto y p-values de SciPy si están disponibles. | Auditoría académica de posibles atajos o sesgos del dataset. |
| `dataset_audit_report.md` | Informe principal estable del preprocesado con resumen ejecutivo, estado de ejecución, glosario de métricas, tablas pre-label vs label-derived, outliers, figuras explicadas, resúmenes numéricos, análisis de concavidad, baseline opcional y recomendaciones. | Markdown. | Documento principal que conviene leer tras cada preprocesado. |
| `dataset_preprocessing_report.md` | Mismo contenido que `dataset_audit_report.md`, escrito como alias explícito del preprocesado final. | Markdown. | Útil al compartir solo artefactos de preprocesado con colaboradores. |
| `validation_summary.json` | Estado global de validación. | JSON con errores/warnings totales y una entrada por proteína. | Confirmar que arrays y metadatos cumplen el contrato. |
| `preprocessing_status.csv` / `preprocessing_status.json` | Estado compacto por proteína. | CSV/JSON con `success`, `failed` o `skipped`, errores y rutas de logs. | Seguimiento operativo en ejecuciones grandes. |
| `preprocessing_run_summary.json` | Resumen de una ejecución concreta. | JSON con `total`, `success`, `skipped`, `failed`, `list_files`, `direct_proteins`, `deduplicated`, `num_workers`, tiempos, duración y estados por proteína. | Registro reproducible de qué se ejecutó exactamente. |
| `figures/` | Gráficas diagnósticas SVG: boxplots combinados por label, boxplots split+label, distribuciones de características, scatter plots, barras de composición y mapas de correlación. | `.svg` por defecto; warnings en `figures/figure_warnings.json`. | Inspección visual de sesgos. No son entrada del modelo. |
| `stats/figure_summaries/*.csv` | Una tabla numérica por figura del informe. | CSV con `n`, media, std, mediana, q25, q75, IQR, mínimo, máximo, outliers, fracción de outliers, skewness y límites IQR. | Soporte numérico reproducible para cada distribución graficada. |
| `figure_warnings.json` | Warnings no fatales de generación de figuras copiados en la raíz del output. | Lista JSON. | Comprobar rápidamente columnas ausentes o problemas de plotting. |
| `logs/protein_id.log` | stdout/stderr de una proteína, incluyendo mensajes de MSMS/APBS. | Log de texto opcional si se desactivan logs por proteína. | Depuración sin romper la barra de progreso. |

### 21.2 Metadatos por proteína

| Ruta | Contenido | Shape / dtype | Uso |
|---|---|---|---|
| `protein_id/metadata.json` | Proveniencia completa: versión de schema, PDB fuente, cadenas, contadores, nombres de características, parámetros de superficie/parches/Zn/labels, sitios aceptados/rechazados, fracciones positivas, warnings y configuración efectiva. | Objeto JSON. | Primer archivo que conviene inspeccionar si un output parece sospechoso. |

### 21.3 `surface/`

| Ruta | Contenido | Shape / dtype | Unidad | Uso |
|---|---|---|---|---|
| `surface/surface.ply` | Malla de superficie molecular para inspección visual, con geometría y atributos de vértice cuando están disponibles. | Archivo PLY. | Coordenadas en Ångström. | PLY viewer, depuración de etiquetas/features y control visual de calidad. |
| `surface/source.pdb` | PDB usado realmente como fuente de la superficie. Puede ser local, descargado, extraído o copiado por el directorio de trabajo MaSIF. | Archivo PDB de texto. | Coordenadas en Ångström. | Trazabilidad y comparación manual con la superficie. |
| `surface/vertices.npy` | Coordenadas de vértices de superficie. La fila `i` es el vértice `v_i`. | `(N, 3)`, `float32`. | Ångström. | Geometría base para features, labels, parches y visualización. |
| `surface/faces.npy` | Caras triangulares de la malla. Cada fila contiene tres índices de vértices. | `(F, 3)`, `int32`. | Índices. | Conectividad para distancias geodésicas, normales y concavidad. |
| `surface/normals.npy` | Vector normal por vértice. La fila `i` corresponde a `vertices[i]`. | `(N, 3)`, `float32`. | Dirección unitaria. | Features geométricas, concavidad aproximada y visualización. |

`N` es el número de vértices de superficie y `F` el número de caras triangulares.

### 21.4 `features/`

| Ruta | Contenido | Shape / dtype | Significado y uso |
|---|---|---|---|
| `features/feature_matrix.npy` | Matriz principal de características por vértice. | `(N, C)`, `float32`. | Entrada principal para datasets/modelos. `C` es el número de características y el orden de columnas está en `feature_names.json`; no debe hardcodearse. |
| `features/feature_names.json` | Nombres de columnas de la matriz de features. | Lista JSON de strings, longitud `C`. | Mapea `feature_matrix[:, j]` a su nombre. |
| `features/charge.npy` | Potencial electrostático o valor relacionado con carga por vértice. | `(N,)`, `float32`. | Aproxima si una zona es más positiva o negativa eléctricamente. |
| `features/hbond.npy` | Score de puentes de hidrógeno por vértice. | `(N,)`, `float32`. | Captura una interacción débil frecuente en biomoléculas. |
| `features/hphob.npy` | Hidrofobicidad por vértice. | `(N,)`, `float32`. | Describe si una zona tiende a evitar o contactar con agua. |
| `features/shape_index.npy` | Descriptor local de forma. | `(N,)`, `float32`. | Codifica geometría local tipo valle, silla o cresta. |
| `features/ddc.npy` | Descriptor de curvatura dependiente de distancia. | `(N,)`, `float32`. | Feature geométrica relacionada con curvatura local y estructura del vecindario. |

Los `.npy` individuales duplican columnas de `feature_matrix.npy` en un formato
cómodo para análisis y gráficas.

### 21.5 `zinc/`

| Ruta | Contenido | Shape / dtype | Unidad | Uso |
|---|---|---|---|---|
| `zinc/zinc_sites.json` | Todos los candidatos Zn, aceptados y rechazados. Cada sitio guarda coordenada, occupancy, chain, estado, razón de rechazo, átomos/residuos coordinantes, número de donadores, vértices semilla proyectados, distancias de proyección, confianza y número de vértices positivos/ambiguos. | Lista JSON. | Ångström para coordenadas/distancias. | Auditoría biológica de cada etiqueta. |
| `zinc/vertex_label_hard.npy` | Ground truth estricto por vértice. | `(N,)`, `uint8`, valores `{0, 1}`. | Sin unidad. | `1` significa positivo claro de sitio Zn; `0` significa no positivo claro. |
| `zinc/vertex_label_soft.npy` | Target continuo de proximidad/confianza Zn. | `(N,)`, `float32`, valores en `[0, 1]`. | Sin unidad. | Entrenamiento o análisis con incertidumbre. No es una probabilidad calibrada. |
| `zinc/vertex_label_ignore.npy` | Máscara de zona ambigua. | `(N,)`, `uint8`, valores `{0, 1}`. | Sin unidad. | `1` marca vértices cerca del borde del sitio que no deberían tratarse como negativos seguros. |
| `zinc/nearest_site_id.npy` | ID del sitio Zn aceptado que da mayor soft score, o `-1` si no hay sitio aceptado. | `(N,)`, `int32`. | IDs de sitio. | Relaciona vértices con `zinc_sites.json`. |
| `zinc/distance_to_nearest_zn.npy` | Distancia euclídea de cada vértice al Zn aceptado más cercano. | `(N,)`, `float32`. | Ångström. | Debug, análisis de labels y baselines opcionales. |
| `zinc/distance_to_nearest_coord_atom.npy` | Distancia euclídea de cada vértice al átomo coordinante aceptado más cercano. | `(N,)`, `float32`. | Ångström. | Comprueba si las etiquetas siguen átomos donadores y no solo la posición del Zn. |
| `zinc/label_components.npz` | Componentes del soft label: `score_distance_to_zn`, `score_distance_to_coord_atoms`, `score_geodesic_from_site_seed` y `distance_to_nearest_site_seed`. | Arrays normalmente `(N,)`; scores `float32`. | Scores sin unidad; distancias en Ångström. | Debug y auditoría metodológica del label suave. |

### 21.6 `patches/`

Un parche `P_i` es el conjunto de vértices alrededor de un vértice central
`v_i`. Los modelos pueden consumir parches como unidades de entrada y producir
un score por parche.

| Ruta | Contenido | Shape / dtype | Unidad | Uso |
|---|---|---|---|---|
| `patches/patch_center_vertex_ids.npy` | ID del vértice central de cada parche. | `(P,)`, `int32`. | IDs de vértice. | Normalmente `P = N` y el parche `i` se centra en el vértice `i`; se guarda explícitamente para evitar ambigüedad. |
| `patches/patch_indices.npy` | IDs de vértices contenidos en cada parche. El padding usa `-1`. | `(P, Kmax)`, `int32`. | IDs de vértice. | Define pertenencia a parches para modelos y vertex pooling. |
| `patches/patch_mask.npy` | Máscara de posiciones válidas de `patch_indices`. | `(P, Kmax)`, `uint8`, valores `{0, 1}`. | Sin unidad. | Distingue vértices reales de padding. |
| `patches/patch_distances.npy` | Distancia desde el centro del parche a cada vértice almacenado. El padding no es válido. | `(P, Kmax)`, `float32`. | Ångström; geodésica o euclídea según config/fallback. | Pooling ponderado por distancia o auditoría geométrica. |
| `patches/patch_rho.npy` | Coordenada polar radial local. | `(P, Kmax)`, `float32`. | Coordenada radial tipo Ångström. | Kernels polares estilo MaSIF. |
| `patches/patch_theta.npy` | Coordenada polar angular local. | `(P, Kmax)`, `float32`. | Radianes. | Kernels angulares estilo MaSIF. |
| `patches/patch_size.npy` | Número de vértices válidos tras selección/cap. | `(P,)`, `int32`. | Conteo. | Comprobar densidad de parches y padding. |
| `patches/patch_effective_radius.npy` | Distancia del vértice seleccionado más lejano al centro. | `(P,)`, `float32`. | Ångström. | Auditar si `max_vertices` reduce el radio efectivo. |
| `patches/patch_was_truncated.npy` | Indica si el parche tenía más vértices que el cap almacenado. | `(P,)`, `uint8`, valores `{0, 1}`. | Sin unidad. | Mide con qué frecuencia el cap MaSIF cambia vecindarios. |
| `patches/pre_truncation_patch_size.npy` | Número de vértices dentro del radio antes de aplicar `max_vertices`. | `(P,)`, `int32`. | Conteo. | Cuantifica información perdida por truncamiento. |
| `patches/patch_labels.npz` | Labels de parche derivados de labels de vértice. | Cada clave tiene shape `(P,)`; hard labels `uint8`, soft/fracciones `float32`. | Sin unidad. | Solo evaluación y análisis de localización; el entrenamiento de NNAF no debe usar ground truth de parche como target de pérdida. |

`Kmax` es `patches.max_vertices` en modos `nearest` y `random`. En modo `all`,
es el tamaño natural máximo de parche dentro de esa proteína. `patch_labels.npz`
contiene:

- `patch_label_hard_center`: `1` si el vértice central es hard-positive.
- `patch_label_hard_any`: `1` si algún vértice válido del parche es hard-positive.
- `patch_label_soft_max`: máximo soft label del parche.
- `patch_label_soft_mean_topq`: media del top `q` de soft labels del parche.
- `patch_positive_fraction`: fracción de vértices válidos con hard label `1`.

### 21.7 `stats/`

| Ruta | Contenido | Shape / dtype | Uso |
|---|---|---|---|
| `stats/protein_summary.json` | Métricas por proteína: átomos, residuos, cadenas, vértices, caras, parches, área, densidad, truncamiento, fracciones positivas, medias/std de features, conteos Zn y concavidad. | Objeto JSON. | Fila fuente de `dataset_summary.csv` y auditoría rápida por proteína. |
| `stats/validation_report.json` | Resultado de validación automática de una proteína. | JSON con `status`, `n_errors`, `n_warnings` y lista de issues. | Decide si `--resume` puede saltar la proteína de forma segura. |

### 21.8 ¿Qué significa una predicción de parche?

El ground truth primario se define a nivel de vértice. Los labels de parche se
derivan de esos labels de vértice, así que la interpretación de un score de
parche depende del target usado durante el entrenamiento.

Si se usa `patch_label_hard_center`, el score significa: "el entorno alrededor
del vértice central parece Zn". Esta es la semántica recomendada para
localización fina porque el score del parche se puede asignar de vuelta a su
vértice central.

Si se usa `patch_label_hard_any`, el score significa: "el parche contiene alguna
zona Zn". Puede ser útil para experimentos de solapamiento, pero puede marcar
como positivo un parche cuyo centro esté lejos del sitio Zn.

Hay dos formas habituales de convertir scores de parche en scores de vértice.

Asignación central:

$$
s_{\mathrm{vertex}}(v_i) = s_{\mathrm{patch}}(P_i)
$$

Vertex pooling:

$$
s_{\mathrm{vertex}}(v) =
\mathrm{Pool}\left(\{s_{\mathrm{patch}}(P_i) : v \in P_i\}\right)
$$

Los centros, índices, máscaras y distancias guardados son suficientes para usar
tanto asignación central como pooling ponderado por distancia.

---

## 22. Ejecución del pipeline

Proteína individual:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --config NNAF/configs/preprocess/default.yaml
```

Varias proteínas directas:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A 2DEF_B 3GHI_A --config NNAF/configs/preprocess/default.yaml
```

Lista de proteínas:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml
```

Varias listas en una misma ejecución:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list data/Zn/train.txt data/Zn/test.txt data/Zn/val.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

`--protein-list` también puede repetirse. Se ignoran líneas vacías, se ignoran
comentarios que empiezan por `#`, y las proteínas duplicadas se eliminan por
defecto manteniendo la primera aparición. Usa `--no-deduplicate` solo si quieres
procesar duplicados deliberadamente y entiendes las posibles colisiones de
directorio de salida.

Lista de proteínas en paralelo con resume:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 8 --resume --continue-on-error
```

PDB local:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein 1ABC_A --input-pdb path/to/1ABC.pdb --config NNAF/configs/preprocess/default.yaml
```

---


## 22.1 Preprocesado en paralelo

Cuando una lista contiene muchas proteínas, procesarlas una a una desaprovecha los
recursos de CPU. Por tanto, el punto de entrada del preprocesado debe soportar
ejecución paralela a nivel de proteína.

El comportamiento implementado es:

```bash
python NNAF/scripts/preprocess/preprocess_data.py --protein-list proteins.txt --config NNAF/configs/preprocess/default.yaml --num-workers 50
```

`--num-workers 1` ejecuta el flujo secuencial. Valores mayores usan
`ProcessPoolExecutor`, con una proteína como unidad de trabajo. Si no se pasa el
flag por CLI, el valor se lee de `parallel.num_workers` en `default.yaml`.
`--resume` salta proteínas cuyos outputs existentes ya pasan validación.
`--continue-on-error` registra una proteína fallida y continúa con el resto de
la lista; los mismos valores por defecto pueden configurarse con
`parallel.resume_completed` y `parallel.continue_on_error`.

Durante la ejecución, el proceso padre muestra una barra de progreso global si
`tqdm` está disponible. La barra avanza cuando una proteína termina, no cuando
empieza, y el postfix muestra conteos `success`, `failed` y `skipped`. Si `tqdm`
no está instalado, el fallback es una línea compacta por proteína terminada, por
ejemplo `[37/100] [OK] 1ABC_A`. Los logs largos de MSMS/APBS permanecen en los
logs por proteína.

Cada worker procesa una proteína distinta. Los outputs deben permanecer aislados
por proteína para que los archivos temporales, logs y arrays generados no colisionen.
Una ejecución paralela debe ser equivalente a ejecutar las mismas proteínas de forma
secuencial.

Los requisitos importantes son:

- cada proteína usa su propio directorio temporal;
- los fallos se registran sin borrar outputs de otras proteínas;
- el `dataset_summary.csv`, el resumen de validación y las gráficas de auditoría
  se construyen después de que terminen todos los workers;
- las operaciones aleatorias, como el submuestreo `random` de parches, siguen siendo
  reproducibles mediante seeds derivadas de `patches.random_seed` y `protein_id`;
- el número de workers es configurable y no debe superar la capacidad real de CPU
  o de entrada/salida;
- `preprocessing_status.csv` y `preprocessing_status.json` registran proteínas
  con estado `success`, `failed` o `skipped`.

Para herramientas externas como MSMS o APBS, el paralelismo debe ser conservador
por defecto porque pueden consumir bastante CPU y acceso a disco. Como guia
practica, empieza con 1-2 workers en portatil, 4-8 en una workstation pequena y
16-50 solo en nodos grandes con memoria y scratch local suficientes. No conviene
igualar automaticamente `num_workers` al numero total de CPUs si MSMS, APBS, los
temporales o el almacenamiento de red se convierten en el cuello de botella.

## 23. Validación

La validación se ejecuta automáticamente al final del preprocesado salvo que se
proporcione:

```bash
--skip-checks
```

para depuración.

El validador comprueba:

- existen los archivos esperados;
- las shapes de los arrays son compatibles;
- las features no contienen NaN ni infinito;
- las hard labels están en `{0, 1}`;
- las soft labels están en `[0, 1]`;
- la ignore mask está en `{0, 1}`;
- las dimensiones de parches son válidas;
- los caps de parches se respetan cuando corresponde;
- la metadata contiene los campos requeridos;
- existe metadata de sitios Zn aceptados;
- la consistencia de labels positivos es razonable.

Cada proteína recibe:

```text
stats/validation_report.json
```

La raíz de outputs recibe:

```text
validation_summary.json
```

Después de terminar el trabajo por proteína también se generan:

```text
dataset_summary.csv
dataset_group_summary.csv
dataset_summary_by_split.csv
dataset_bias_report.md
dataset_audit_report.md
dataset_preprocessing_report.md
figures/
stats/figure_summaries/
figure_warnings.json
```

Los outputs existentes pueden revalidarse con:

```bash
python NNAF/scripts/preprocess/validate_preprocess.py --output-root NNAF/outputs/preprocess
```

Para proteínas reales, validar al menos:

- la superficie tiene un número no nulo de vértices y caras;
- las features no contienen NaN ni infinito;
- los candidatos Zn están aceptados o rechazados con razones explícitas;
- proteínas positivas con sitios Zn aceptados producen hard o soft positives;
- se entiende la fracción de truncado de parches;
- el informe de sesgo del dataset no revela atajos triviales entre train/test.

---

## 24. Limitaciones actuales y TODOs

- La generación de superficies reales todavía depende del stack MaSIF incluido y
  de herramientas externas estilo MSMS/APBS/reduce.
- Las etiquetas y parches geodésicos usan caminos mínimos sobre la malla; en
  superficies muy grandes puede hacer falta una implementación por streaming o
  por lotes.
- Shape index puede caer a ceros si faltan los filtros de curvatura de PyMeshLab.
- La concavidad local es solo una primera aproximación, no un detector completo
  de pockets.
- La integración opcional con fpocket o profundidad respecto a convex hull aún no
  está implementada.
- Los módulos antiguos de MaSIF se conservan con arreglos mínimos de imports. La
  limpieza adicional debería hacerse solo cuando los datasets y modelos de NNAF
  se hayan estabilizado.

---

## 25. Interpretación práctica

El pipeline de preprocesado no debe tratarse como una caja negra. Las decisiones
metodológicas más importantes son:

1. cómo se aceptan o rechazan candidatos Zn;
2. cómo se proyecta la información atómica de unión de Zn sobre la malla de superficie;
3. cómo se construyen las hard, soft e ignore labels;
4. cómo se definen y truncan los parches;
5. si existen atajos o sesgos a nivel de dataset.

El objetivo no es solo crear tensores de entrada para un modelo. El objetivo es
crear una representación auditable donde cada etiqueta y cada parche puedan
rastrearse hasta supuestos explícitos.

---

## Apendice. Caracteristicas Zn de superficie v2 opcionales

`modern_masif` incluye una segunda version modular de caracteristicas orientadas
a Zn. La implementacion esta en `src/core/features/zn_surface_features_v2.py` y
`src/core/features/aaindex_surface_projection.py`. Tambien existe la CLI
compatible `python -m preprocessing.features.zn_surface_features_v2`.

Estas caracteristicas son descriptores derivados de la proteina, no etiquetas.
No usan coordenadas reales del Zn, distancias al Zn, etiquetas conocidas de
residuos coordinantes, predictores externos de sitios Zn, ni registros `HETATM`
como metales, ligandos, aguas o cofactores. Solo se usan registros `ATOM` de la
proteina y los vertices de la superficie ya generada. Esto evita introducir
ground truth dentro de las entradas del modelo.

### Lewis estricto

El canal antiguo `zn_lewis_donor` era amplio y podia comportarse como un mapa
generico de polaridad. La version v2 estricta usa solo atomos de cadena lateral
habituales en coordinacion de Zn:

| Atomo de residuo | Tipo | Peso |
|---|---:|---:|
| `CYS SG` | S | 1.00 |
| `HIS ND1` / `HIS NE2` | N | 0.90 |
| `ASP OD1` / `ASP OD2` | O | 0.65 |
| `GLU OE1` / `GLU OE2` | O | 0.65 |

No se cuentan el oxigeno backbone, el nitrogeno backbone, `SER`, `THR`, `TYR`,
`ASN`, `GLN`, `MET` ni atomos polares genericos en el numerador estricto.

Para un vertice \(v\), los atomos candidatos se agrupan por residuo y se usa
solo la mayor contribucion de cada residuo:

$$
score(v) =
\log\left(1 +
\sum_r \max_{a \in r}
w(a)\exp\left(-\frac{\|v-a\|^2}{2\sigma^2}\right)
\right)
$$

Asi un aspartato o glutamato con dos oxigenos no cuenta como dos ligandos
independientes. Los parametros por defecto son `sigma = 1.5 A` y
`cutoff = 4.5 A`. El grupo escribe `zn_lewis_strict`, `zn_N_density`,
`zn_O_density`, `zn_S_density`, `zn_ched_density` y `zn_specificity_ratio`.

`zn_specificity_ratio` divide la densidad estricta CHED por una densidad polar
N/O/S mas amplia. Su objetivo es distinguir una zona especificamente compatible
con Zn de una zona que simplemente es polar.

### Proyeccion de AAindex

La version v2 puede proyectar escalas AAindex1 a la superficie mediante un mapeo
por atomo representativo. Por defecto, cada valor de residuo se ancla en el
C-alpha y se interpola hacia los vertices con un kernel gaussiano:

$$
AAIndex_i(v) =
\frac{
\sum_r value_i(r)\exp\left(-\frac{\|v-CA_r\|^2}{2\sigma_{aa}^2}\right)
}{
\sum_r \exp\left(-\frac{\|v-CA_r\|^2}{2\sigma_{aa}^2}\right)
}
$$

Los accessions por defecto son `CHAM820101`, `CHAM830107`, `CHAM830108` y
`ZIMJ680103`. Los valores AAindex se normalizan entre los 20 aminoacidos antes
de proyectarse (`zscore_20aa` por defecto).

### Compactacion C-alpha y constelaciones CHED

Los sitios Zn suelen implicar varios residuos cercanos en 3D. Por eso la version
v2 calcula descriptores de compactacion C-alpha antes de proyectarlos a la
superficie. Para cada C-alpha, los vecinos se seleccionan dentro de `radius_ca`
(`6 A` por defecto); despues se usa la distancia media a los `k_ca` vecinos mas
cercanos dentro de ese radio:

$$
compactness(r) =
\exp\left(-\frac{mean\_knn\_CA\_distance(r)}{\tau_{ca}}\right)
$$

Para residuos CHED se aplica la misma idea restringida a Cys, His, Asp y Glu.
Tambien se cuentan los C-alpha CHED cercanos dentro de `radius_ca`. El canal mas
selectivo es:

$$
ched\_constellation\_score(v) =
projected\_ched\_density(v)
\cdot projected\_ched\_compactness(v)
\cdot \min\left(1, \frac{projected\_ched\_neighbor\_count(v)}{3}\right)
$$

Este canal intenta reducir el peso de histidinas aisladas o residuos acidos
aislados que producirian manchas poco especificas.

### Uso

Para depurar un par PDB/malla:

```bash
python -m preprocessing.features.zn_surface_features_v2 --mesh path/to/mesh.ply --pdb path/to/protein.pdb --out path/to/zn_surface_features_v2.npz --aaindex path/to/aaindex1 --sigma-lewis 1.5 --cutoff-lewis 4.5 --sigma-aa 4.0 --cutoff-aa 12.0 --sigma-ca 4.0 --cutoff-ca 12.0
```

Para integrarlo en el preprocesado:

```bash
python scripts/Precompute/precomputeProtein.py -p 1ABC_A --output-root data/data_preparation/zn_v2_debug --zn --zn-surface-features-v2 --zn-v2-aaindex-path path/to/aaindex1 --compute-stats data/datasets/Zn/train.txt
```

La salida contiene `precompute/_input_feat.npy` con los canales v2 anadidos,
`precompute/_input_feat_names.npy` con el orden exacto.

No hay un tensor de entrenamiento separado para los canales v2. El loader lee
solo `_input_feat.npy` y usa `_input_feat_names.npy` para seleccionar columnas
por nombre. La CLI independiente de v2 puede seguir escribiendo un `.npz` para
debug, pero la salida normal de precompute mantiene todas las entradas del
modelo dentro de un unico `_input_feat.npy`.

### Por que el visor PLY muestra muchos campos

El visor PLY muestra todas las propiedades escalares guardadas en cada vertice
de la superficie. Esa lista no es lo mismo que el conjunto de features que usa
un modelo durante el entrenamiento. El entrenamiento debe decidir sus canales a
partir de `precompute/_input_feat_names.npy` y de la configuracion del
experimento.

En una superficie Zn v2 pueden aparecer varios tipos de campos:

- propiedades MaSIF base, como `charge`, `hbond` y `hphob`;
- etiquetas Zn, como `zn_label` o `zn_labels`, que sirven para visualizar y
  evaluar, pero nunca como entrada del modelo;
- canales v2 estrictos o de diagnostico;
- canales AAindex solo si se proporciono una fuente AAindex durante el
  preprocesado.

La version v2 esta descompuesta a proposito. No es una unica feature, sino un
conjunto de mapas interpretables para poder hacer ablations. Por ejemplo, se
puede separar una densidad amplia de oxigenos de un mapa mas selectivo de
constelaciones CHED.

| Campo PLY | Origen | Usar como input? | Significado |
|---|---|---|---|
| `charge` | MaSIF/APBS | Si, baseline | Potencial electrostatico proyectado a la superficie. |
| `hbond` | MaSIF | Si, baseline | Propension local a formar puentes de hidrogeno. |
| `hphob` | MaSIF | Si, baseline | Hidrofobicidad/hidropatia local. |
| `zn_label`, `zn_labels` | Ground truth Zn | No | Etiqueta de vertice o parche para visualizacion/evaluacion. No debe usarse nunca como feature de entrada. |
| `zn_lewis_strict` | Lewis estricto v2 | Primera feature v2 recomendada | Score compacto CHED-only compatible con coordinacion Zn. |
| `zn_N_density` | Lewis estricto v2 | Ablation/diagnostico | Contribucion de nitrogenos His ND1/NE2. |
| `zn_O_density` | Lewis estricto v2 | Ablation/diagnostico | Contribucion de oxigenos carboxilato Asp/Glu. Puede ser mas amplia que el sitio final. |
| `zn_S_density` | Lewis estricto v2 | Ablation/diagnostico | Contribucion de azufre Cys SG. Suele ser dispersa e informativa. |
| `zn_ched_density` | Lewis estricto v2 | Normalmente redundante con `zn_lewis_strict` | Densidad CHED estricta antes de compararla con polaridad generica. |
| `zn_specificity_ratio` | Lewis estricto v2 | Experimental | Ratio entre densidad CHED estricta y densidad polar N/O/S amplia. Ayuda a separar quimica compatible con Zn de polaridad generica. |
| `ca_local_compactness` | C-alpha v2 | Control/experimental | Compactacion local general de residuos. No es especifica de Zn y puede introducir sesgo estructural global. |
| `ched_ca_compactness` | C-alpha v2 | Ablation recomendada | Compactacion restringida a residuos CHED. |
| `ched_constellation_score` | C-alpha v2 | Primera feature v2 recomendada | Alto cuando varios residuos CHED forman una constelacion local compacta. Disenada para reducir manchas por histidinas aisladas. |
| `aaidx_CHAM820101_polarizability` | AAindex | Solo si AAindex estaba activado | Polarizabilidad del residuo proyectada desde C-alpha. |
| `aaidx_CHAM830107_charge_transfer` | AAindex | Solo si AAindex estaba activado | Capacidad de transferencia de carga proyectada desde C-alpha. |
| `aaidx_CHAM830108_charge_transfer_donor` | AAindex | Solo si AAindex estaba activado | Capacidad donadora de transferencia de carga proyectada desde C-alpha. |
| `aaidx_ZIMJ680103_polarity` | AAindex | Solo si AAindex estaba activado | Escala de polaridad de Zimmerman proyectada desde C-alpha. |

Si se usa `--zn-surface-features-v2` sin `--zn-v2-aaindex-path` ni
`--zn-v2-aaindex-values-path`, las ejecuciones nuevas no escriben canales
AAindex. Algunas ejecuciones antiguas generaban canales AAindex a cero como
placeholders; si aparecen en un root creado sin fuente AAindex, conviene
regenerar ese root con `--force`.

### Que canales conviene usar primero

Orden recomendado:

1. `masif_base`: baseline con los canales MaSIF originales.
2. `base_plus_zn_v2_strict`: anade solo `zn_lewis_strict`.
3. `base_plus_zn_v2_ca`: anade `ched_ca_compactness` y
   `ched_constellation_score`.
4. `base_plus_zn_v2_nos`: prueba si separar N/O/S aporta senal util.
5. `base_plus_zn_v2_aaindex`: solo si AAindex se proporciono de verdad.
6. `base_plus_zn_v2_all`: ablation final despues de revisar los grupos pequenos.

Para localizacion, el primer par mas interpretable suele ser
`zn_lewis_strict` mas `ched_constellation_score`. No conviene empezar por
`base_plus_zn_v2_all`, porque dificulta saber si el rendimiento viene de una
senal quimica localizada o de descriptores amplios correlacionados.

La seleccion de features puede ser completamente manual en los YAML de
experimentos. Por ejemplo, MaSIF base mas solo Lewis estricto:

```yaml
features:
  mode: all
  group: masif_base
  include: [zn_lewis_strict]
```

MaSIF base mas solo el score de constelacion CHED:

```yaml
features:
  mode: all
  group: masif_base
  include: [ched_constellation_score]
```

Una sola feature, sin los canales MaSIF base:

```yaml
features:
  mode: only
  features: [ched_constellation_score]
```

El ejemplo `scripts/Train/experiments/ablations/zn_v2_feature_sets.yaml`
contiene ablations listas para editar con estos casos.

### Normalizacion de los nuevos canales

La configuracion recomendada para entrenar es:

1. calcular las features v2 con `--zn-v2-normalization none`;
2. ejecutar precompute con `--compute-stats data/datasets/Zn/train.txt`;
3. entrenar usando el `normalization_stats.json` generado.

Ese fichero de stats se calcula solo con proteinas de train. Lee la ultima
dimension real de `_input_feat.npy`, usa `_input_feat_names.npy` como
`feature_order` e incluye por tanto cualquier canal v2 que se haya anadido al
tensor. Validacion y test deben reutilizar esas mismas stats de train.

La excepcion son las escalas AAindex: sus valores se normalizan entre los 20
aminoacidos antes de proyectarlos (`zscore_20aa` por defecto). Esto no es fuga
de datos porque usa una escala fija de residuos, no datos train/val/test. Los
canales AAindex proyectados, si existen, tambien entran despues en
`normalization_stats.json`.

Grupos recomendados para ablations:

| Grupo | Significado |
|---|---|
| `masif_base` | Solo los canales MaSIF originales. |
| `base_plus_zn_v2_strict` | MaSIF mas `zn_lewis_strict`. |
| `base_plus_zn_v2_nos` | MaSIF mas densidades estrictas N/O/S separadas. |
| `base_plus_zn_v2_aaindex` | MaSIF mas canales AAindex proyectados. |
| `base_plus_zn_v2_ca` | MaSIF mas compactacion/constelacion CHED. |
| `base_plus_zn_v2_all` | MaSIF mas todos los canales v2. |

Mas caracteristicas no significa necesariamente mejor rendimiento. La idea es
comparar cada grupo con el baseline MaSIF y revisar visualmente si el canal esta
localizado. Una senal de alarma es que los valores altos de una feature ocupen
mas del 30-40 por ciento de la superficie.
