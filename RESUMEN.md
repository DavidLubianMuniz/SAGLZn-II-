# Proyecto ModernMaSIF

El objetivo de este documento es comprender, con detalle, el flujo completo del proyecto: desde el preprocesado de proteínas hasta los distintos modelos y sus decisiones de diseño.

# Índice

1. [Preprocesado](#1-preprocesado)

    - 1.1. [Punto de entrada del preprocesado](#11-punto-de-entrada-del-preprocesado)

    - 1.2. [Descarga](#12-descarga)

    - 1.3. [Triangulación](#13-triangulación)

    - 1.4. [Precompute](#14-precompute)

2. [Preparación de dataset](#2-preparación-de-dataset)

    - 2.1. [Formato de los datasets](#21-formato-de-los-datasets)

    - 2.2. [Preprocesado del dataset](#22-preprocesado-del-dataset)

    - 2.3. [Análisis del dataset](#23-análisis-del-dataset)

    - 2.4. [Normalización del dataset](#24-normalización-del-dataset)

3. [Core de Modern MaSIF (MMaSIF)](#3-core-de-modern-masif-mmasif)

    - 3.1. [CNN de MaSIF](#31-cnn-de-masif)

    - 3.2. [Kernels gaussianos](#32-kernels-gaussianos)

    - 3.3. [Poolers](#33-poolers)

        - 3.3.1. [Max Pooling](#331-max-pooling)

        - 3.3.2. [LSE Pooling](#332-lse-pooling)

        - 3.3.3. [Gmean Pooling](#333-gmean-pooling)

        - 3.3.4. [Attention Pooling](#334-attention-pooling)

        - 3.3.5. [Graph Attention Pooling](#335-graph-attention-pooling)

    - 3.4. [Nomenclatura de los modelos](#34-nomenclatura-de-los-modelos)

    - 3.5. [Modelos](#35-modelos)

        - 3.5.1. [MIL Embedding](#351-mil-embedding)

            - 3.5.1.1. [MILSEmbeddingGNN](#3511-milsembeddinggnn)

        - 3.5.2. [MIL Instance](#352-mil-instance)

            - 3.5.2.1. [MILInstanceMLP](#3521-milinstancemlp)

            - 3.5.2.2. [MILSInstanceMLP](#3522-milsinstancemlp)

            - 3.5.2.3. [MILSFeatureExpertMLP](#3523-milsfeatureexpertmlp)

            - 3.5.2.4. [MILSInstanceGNN](#3524-milsinstancegnn)

        - 3.5.3. [MIL Hybrid](#353-mil-hybrid)

            - 3.5.3.1. [MILHybridMLP](#3531-milhybridmlp)

            - 3.5.3.2. [MILSHybridMLP](#3532-milshybridmlp)

    - 3.6. [Decisiones de diseño](#36-decisiones-de-diseño)

        - 3.6.1. [Función de pérdida](#361-función-de-pérdida)

        - 3.6.2. [Regularización](#362-regularización)

        - 3.6.3. [Función de activación](#363-función-de-activación)

        - 3.6.4. [Temperatura sobre logits](#364-temperatura-sobre-logits)

4. [Experimentación](#4-experimentación)

# 1. Preprocesado

En esta sección se describen los pasos del preprocesado y las decisiones de diseño más importantes.

## 1.1. Punto de entrada del preprocesado

El punto de entrada del preprocesado es el script [`scripts/Precompute/precompute_protein.py`](scripts/Precompute/precompute_protein.py).

Al ejecutarlo, se pueden indicar distintos parámetros de preprocesado. Como la búsqueda de buenos modelos e hiperparámetros ya es compleja de por sí, se suele trabajar con una configuración de preprocesado estable y controlada. Los parámetros disponibles son:

- `patch_radius`: radio de los parches que se extraen de la superficie. Por defecto vale 12, que es el valor usado por MaSIF original.

- `max_shape_index`: número máximo de vértices permitidos por parche. Por defecto vale 200.

- `mesh_resolution`: resolución objetivo de la malla tras la triangulación. Por defecto vale 1.7. Este parámetro permite controlar, indirectamente, la densidad de vértices final.

- `compute_iface`: indica si se deben calcular etiquetas de interfaz. Por defecto es `False`. Estas etiquetas se usan como ground truth en problemas como MaSIF-site.

- `visualize`: útil para depuración; permite visualizar cada proteína tras su triangulación.

- `force`: fuerza la sobrescritura del preprocesado de una proteína si ya existía. Por defecto es `False`.

Con estos parámetros se crea un directorio en `data/data_preparation/` identificado por la combinación de hiperparámetros. Dentro de ese directorio se crean subdirectorios por proteína.

A partir de ahí se ejecutan, en orden, las tres fases clave:

1. Descarga
2. Triangulación
3. Precompute

## 1.2. Descarga

La lógica de descarga está en [`src/masif/data_preprocessing/pdb_download.py`](src/masif/data_preprocessing/pdb_download.py).

En esta fase se prepara la estructura de carpetas y se descarga el PDB con Biopython. Biopython es una librería de Python para trabajar con datos biológicos, y aquí se usa para recuperar estructuras PDB desde el servidor de wwPDB.

El fichero descargado se conserva como versión "raw". Después, se protona porque la información de hidrógenos es importante para cálculos químicos posteriores (cargas y propiedades de enlace de hidrógeno).

La protonación se realiza con `reduce2` mediante la función `protonate` de [`src/masif/internal/input_output/protonate.py`](src/masif/internal/input_output/protonate.py). Esta función invoca `mmtbx.reduce2`, fuerza salida en formato PDB y escribe el resultado en el fichero de salida indicado.

Al terminar esta fase ya se dispone, por proteína, de:

- un PDB descargado sin protonar (`*_raw.pdb`),
- un PDB protonado (`*.pdb`),

que será la entrada de la fase de triangulación.

## 1.3. Triangulación

La lógica principal de esta fase está en [`src/masif/data_preprocessing/pdb_extract_and_triangulate.py`](src/masif/data_preprocessing/pdb_extract_and_triangulate.py), dentro de la función `triangulate(...)`.

Esta fase transforma el PDB protonado en una superficie 3D triangulada (malla), y además calcula atributos físicoquímicos por vértice. El resultado final es un fichero `.ply` listo para la fase de precompute.

Lo primero que se hace es seleccionar qué cadenas del PDB se van a procesar, hay proteínas con múltiples cadenas y a veces solo interesa una parte, por ejemplo, en el identificador `1MBN_A`, se indica que de la proteína con id `1MBN` se quiere la cadena `A`.

Una vez se indican las cadenas de interés hay que extraerlas del PDB protonado, que puede contener información de otras cadenas que no se quieren procesar. Para esto se utiliza la función `extractPDB(...)` en [`src/masif/internal/input_output/extractPDB.py`](src/masif/internal/input_output/extractPDB.py). Es código es herdado directamente de Gainza y no se ha modificado, por tanto no se entra en detalle, básicamente con biopython se parsea el PDB y se escriben las cadenas de interés en un nuevo fichero PDB.

Tras obtener únicamente las cadenas de interés en el PDB, se calcula la superficie molecular con MSMS. MSMS es una herramienta para calcular superficies moleculares trianguladas a partir de estructuras atómicas. Su objetivo es convertir un PDB en una malla tridimensional que represente la superficie accesible de la proteína. Se utiliza el script `computeMSMS(...)` en [`src/masif/internal/triangulation/computeMSMS.py`](src/masif/internal/triangulation/computeMSMS.py) para esta tarea.

Antes de llamar a MSMS el PDB se convierte al format `.xyzrn` con el script `xyzrn.py` en [`src/masif/internal/triangulation/xyzrn.py`](src/masif/internal/triangulation/xyzrn.py). La diferencia entre el formato PDB y el formato `.xyzrn` es que este último incluye, por cada átomo, sus coordenadas (x, y, z), su radio atómico (r) y una etiqueta de tipo atómico (n) mientras que el formato PDB es más general y contiene información adicional como residuos, cadenas, etc. Este código también es heredado de Gainza y no se ha modificado, lo único que hace es generar un fichero `.xyzrn` a partir del PDB, ya que es uno de los formatos de entrada que acepta MSMS.

Una vez se tiene el formato `.xyzrn`, se llama a MSMS con los siguientes parámetros:

- `-density`: controla la densidad de puntos en la superficie. Un valor más alto genera una malla más densa, se establece en 3.0.

- `-hdensity`: controla la densidad de puntos en regiones de alta curvatura. También se establece en 3.0.

- `-probe`: define el radio de la sonda que "recorre" la molécula para determinar la superficie accesible. Un valor común es 1.5 Å, que es el radio aproximado de una molécula de agua.

- `-if`: especifica el fichero de entrada en formato `.xyzrn`, que contiene coordenadas atómicas, radios y etiquetas. Este formato se genera a partir del PDB con el script `xyzrn.py`.

- `-of`: define el prefijo (nombre) de los ficheros de salida que MSMS generará, incluyendo `.vert` (vértices), `.face` (caras) y `.area` (áreas por vértice).

- `-af`: también define el prefijo (nombre) para los ficheros de salida, pero específicamente para la información de áreas. En este caso se usa el mismo prefijo que con `-of`.

LLamando a MSMS con estos parámetros se obtienen 3 archivos diferentes:

- `<output_base>.vert`: contiene las coordenadas de los vértices de la malla.
- `<output_base>.face`: contiene la información de las caras (triángulos) de la malla, es decir, qué vértices forman cada cara.
- `<output_base>.area`: contiene el área asociada a cada vértice, que es útil para cálculos posteriores como la hidrofobicidad.

A continuación, se utiliza la función `read_msms(...)` en [`src/masif/internal/triangulation/computeMSMS.py`](src/masif/internal/triangulation/computeMSMS.py) para leer estos archivos y cargar la información de la malla en memoria. Es un código heredado, así que no se entra en detalle.

Con esto ya se tiene en memoria la malla 3D de la proteína, es decir, el array de vértices, caras, normales, areas y etiquetas atómicas. Con esto se calculan algunas característica químicas básicas, concretamente el `vertex_hbond` (potencial de enlace de hidrógeno) con [`src/masif/internal/triangulation/computeCharges.py`](src/masif/internal/triangulation/computeCharges.py) y el `vertex_hphob` (hidrofobicidad) con [`src/masif/internal/triangulation/computeHydrophobicity.py`](src/masif/internal/triangulation/computeHydrophobicity.py) usando la escala de Kyte-Doolittle.

Ninguno de los dos métodos se ha tocado respecto a lo que hizo Gainza, es decir, todo se calcula tal cual al MaSIF original, por tanto no se entra en detalle de cada función, que además requieren bastante conocimiento de química para entenderlas.

Ahora que ya se tiene la malla en memoria y las características químicas por vértice, se utiliza PyMeshLab para regularizar la malla, es decir, para hacer un remallado que reduzca la complejidad de la malla y mejore su calidad numérica. Esto se hace con el script `fixmesh.py` en [`src/masif/internal/triangulation/fixmesh.py`](src/masif/internal/triangulation/fixmesh.py).

En la función `fix_mesh(...)` se pasa la malla 3D de MSMS y se aplica un remallado isotrópico. Esto significa que se intenta mantener una longitud de arista uniforme en toda la malla, controlada por el parámetro `mesh_resolution`. Un valor más bajo genera una malla más densa, mientras que un valor más alto genera una malla más ligera. Para realizar esto, primero se obtienen los bbox_min y bbox_max, que son las coordenadas mínimas y máximas de la malla, y se calcula el tamaño de la proteína como la distancia entre estos dos puntos (como meter la proteína dentro de una caja y medir su diagonal).

A continuación, se calcula el target_len, es decir, la longitud objetivo de arista que viene dada por el parámetro `mesh_resolution`. Con esta longitud se calcula el target_pct que es el porcentaje de reducción de la malla que se quiere aplicar. Por ejemplo, si la malla original tiene 10000 vértices y se quiere una longitud objetivo que implica reducir a 2000 vértices, el target_pct sería 0.2 (20%). Concretamente el target_pct se calcula como:

$100 * \frac{\text{target\_len}}{\text{diag\_len}}$

donde diag_len es la diagonal de la caja que contiene la proteína y target_len es la longitud objetivo de arista. Este porcentaje se interpreta como el porcentaje de vértices que se quiere conservar tras el remallado.

Además hay un parámetro `detail` que controla el detalle de la malla de forma adicional a `target_pct`, puede tomar valor 'low', 'medium' (por defecto) o 'high', y aumenta o disminuye tanto la resolución final como la calidad del filtrado.

A continuación hay un bucle while que aplica el filtrado isotrópico, este consiste en eliminar vértices de la malla de forma iterativa hasta alcanzar el porcentaje objetivo de reducción. En cada iteración se calcula el número actual de vértices y se compara con el número objetivo (calculado a partir del target_pct). Si el número actual es mayor que el objetivo, se aplica un filtrado isotrópico con el método `simplification_quadric_edge_collapse_decimation` de PyMeshLab, que elimina vértices de forma inteligente para mantener la calidad de la malla. Este proceso se repite hasta alcanzar el número objetivo de vértices.

Esto es una simplificación ya que el proceso no es trivial de comprender, esto lo hace PyMeshLab automáticamente. Ahora tenemos una nueva malla 3D simplificada respecto a lo proporcionado por MSMS, hay que adaptar la información química calculada antes de la transformación a la nueva malla, para ello se usa el método `assignChargesToNewMesh(...)` que asigna las características químicas a los nuevos vértices de la malla regularizada por vecinos cercanos, es un código heredado así que no se profundiza en el funcionamiento.

También se calcula una nueva característica, `vertex_charge`, que es la carga electrostática por vértice. Para ello se utiliza APBS mdiante el método `computeAPBS(...)` en [`src/masif/internal/triangulation/computeAPBS.py`](src/masif/internal/triangulation/computeAPBS.py). APBS es una herramienta para calcular campos electrostáticos en sistemas biomoleculares, de nuevo, es un método heredado así que no se entra en detalle de su funcionamiento.

Finalmente en esta etapa se calcula el `iface` en caso de requerirlo (parámetro de entrada). Para ello se genera una segunda malla MSMS de la estructura completa (sin extraer cadenas) y se compara con la malla de la cadena extraída. Se calcula la distancia al punto más cercano entre ambas mallas y se marcan como interfaz aquellos vértices cuya distancia al cuadrado es mayor o igual a 2.0 (lo que equivale aproximadamente a una distancia de 1.4 Å). El resultado es un vector binario `iface` por vértice que indica si cada vértice pertenece a la interfaz o no. Esto está sacado directamente del código de Gainza.

Con todo esto ya se almacena la malla final en formato `.ply`, este formato almacena toda la malla en un único fichero y además permite incluir atributos por vértice, es decir, las características químicas también se incluyen.

En esta fase ya hemos obtenido una malla 3D simplificada de la proteína con las características químicas por vértice calculadas, y opcionalmente con etiquetas de interfaz.

## 1.4. Precompute

La lógica de esta fase está en [`src/masif/data_preprocessing/precompute.py`](src/masif/data_preprocessing/precompute.py).

En esta fase se extraen los parches de la malla 3D y se calculan características adicionales por parche, como el shape index. Lo primero que se hace es leer la malla 3D en formato `.ply` que se generó en el paso anterior, para ello se utiliza la función `read_data_from_surface(...)`, esta función no solo carga en memoria la malla sino que la divide en parches, esta es la principal división que se hace de la proteína, devuelve una lista de características por parche, una lsita de coordenadas angulares y polares por parche, la lista de índices de vértices por parche y una lista de etiquetas de interfaz por parche (si se han calculado).

Para realizar la división primero se obtienen con las coordenadas de cada vértice del modelo 3D, después se obtienen las características ya calculadas por vértice (cargas, hidrofobicidad, área, etc.), también se obtiene la normal de cada vértice. Con toda esta información por vértice, se procede a calcula lar coordadas polares y angulares de cada parche en la malla, para hacer esto se usa el algoritmo de Dijkstra para calcular la distancia geodésica entre vértices y después se calculan las coordenadas polares y angulares a partir de estas distancias. El resultado es una lista de parches, cada parche con sus características químicas, coordenadas polares y angulares, índices de vértices y etiquetas de interfaz. Todo este procedimiento se hereda de Gainza, por lo que los cálculos exactos que se realizan no se han modificado.

Una vez se obtienen todas las características mencioandas por parche (y por tanto por vértice), se deben calcular las características geométricas restantes, para ello primeramente se calcula la curvatura media y gaussiana. Se ha tenido que modificar ligeramente el código que realizaba esto ya que depende de la malla 3D y por tanto se ha portado a PyMeshLab, por suerte, en PyMeshLab hay un método llamado `_apply_filter(...)` con un parámetros `curvaturetype` que puede tomar valores 'mean' o 'gaussian', este método aplica directamente el cálcilo de la curvatura media y gaussiana sobre la malla, esto hace que el código no tenga ninguna complejidad, simplemente PyMeshLab se encarga de realizar los cálculo de la curvatura de los vértices.

Con la curvatura media se calcula el shape index con la fórmula que usaba Gainza, en el código original. Además se realizan algunas normalizaciones como de la carga electrostática para que esté entre 0 y 1. Con esto se tienen todas las características necesarias, ahora solo queda formatearlas correctamente para que tengamos las características de cada vértice y a que parche pertenece cada uno, lo cual es hace al final de esta función `read_data_from_surface(...)` y se devuelve toda esta información.

Una vez ya se tiene se realiza un pequeño análisis de cuantos vértices tiene cada parche, si se cumple con el radio geodésico de los parches o no y se almacena toda la información en ficheros `.npy` que permiten acceder a la información de forma sencilla. Además como se mencionó se añade el cálculo de dos listas, una que tiene para cada parche al lista de vecinos cercanos a ese parche y otro que tiene para cada parche las distancias geodésicas a sus vecinos cercanos, esto se hace para facilitar el entrenamiento de los modelos posteriores.

Con esto se completa el preprocesado obteniendo toda la información de cada parche.

# 2. Preparación de dataset

En esta sección se muestra como haciendo uso del preprocesado individual de cada proteína como se ha explicado en la sección anterior se prepara un dataset completo para el entrenamiento de modelos.

## 2.1. Formato de los datasets

El dataset usado para entrenar modelos de MaSIF site es de 150 proteínas solo para entrenamiento, y otras tantas para validación y test (esto se debe a que hay proteínas de sobra para este problema pero se ha decidido limitar la cantidad para que se parezca más al problema real final). El peso de preprocesar todas estas proteínas puede llegar a los 200 GB fácilmente, así que no es viable almacenar permanentemente toda la información.

Para solventar esto se almacena un .txt que contiene un ID de proteína por cada línea, este ocupa muy poco y permite identificar que proteína están en cada dataset (train, val y test). Este .txt se podrá procesar posteriormente, pero nos permite no tener que tener todo preprocesado de forma constante.

## 2.2. Preprocesado del dataset

Para generar todos los datos necesarios de cada proteína se utiliza el script [`scripts/Precompute/precompute_list_proteins.py`](scripts/Precompute/precompute_list_proteins.py). Su funcionamiento es muy simple, un bucle que por cada línea ejecuta la función de preprocesar una proteína a partir del ID, eso se repite hasta terminar la línea. Sin embargo, esto es extremadamente lento así que se utiliza una librería de paralelización para utilizar todas las CPUs disponibles, aunque esto hace uso de una gran cantidad de memoria RAM (cientos de GB).

## 2.3. Análisis del dataset

Una vez preprocesado el dataset se debe realizar un análisis para comprobar que el preprocesado se ha realizado correctamente, además nos permitirá ver posibles anomalías como nulos, características con valores extraños y en general entender mejor el conjunto de datos. Para el análisis se utiliza el script [`scripts/Precompute/feature_stats.py`](scripts/Precompute/feature_stats.py). La salida se puede ver a continuación:

```
Stats for Feature 'electrostatics':
  Min: -1.0
  Max: 0.9995844651772207
  Mean: 0.10767443475695027
  Std: 0.5190261469441447
  Median: 0.16004759927453202
  25th percentile: -0.32553485283680555
  75th percentile: 0.566838054189272
  95th percentile: 0.8331503730609859
  Skewness: -0.26590896340390874
  Kurtosis: -1.1038062938347115
  % NaNs: 0.00%
  % Zeros: 1.71%
  Unique values count: 1605803
  Shapiro-Wilk p-value: 0.0000 (Follows normal distribution: False)

Stats for Feature 'hydropathy':
  Min: -0.6999998233551639
  Max: 0.699999848215169
  Mean: 0.057420307372186175
  Std: 0.1918925738395279
  Median: 0.09631144763305606
  25th percentile: -0.09158715644023845
  75th percentile: 0.18664189361699393
  95th percentile: 0.33836835224678746
  Skewness: -0.3542926649234252
  Kurtosis: 0.025452881878120337
  % NaNs: 0.00%
  % Zeros: 2.53%
  Unique values count: 313032401
  Shapiro-Wilk p-value: 0.0000 (Follows normal distribution: False)

Stats for Feature 'hbond':
  Min: -1.0
  Max: 0.999991
  Mean: -0.02461541694613547
  Std: 0.2753667076941907
  Median: 0.0
  25th percentile: 0.0
  75th percentile: 0.0
  95th percentile: 0.463037
  Skewness: -0.2785152231493154
  Kurtosis: 4.679350879975428
  % NaNs: 0.00%
  % Zeros: 71.32%
  Unique values count: 408799
  Shapiro-Wilk p-value: 0.0000 (Follows normal distribution: False)

Stats for Feature 'shape_index':
  Min: -1.0
  Max: 1.0
  Mean: -0.044649737482010704
  Std: 0.2695077034205084
  Median: -0.025920000000000054
  25th percentile: -0.17730466666666667
  75th percentile: 0.09182266666666661
  95th percentile: 0.3558973333333333
  Skewness: 0.037362276816561873
  Kurtosis: 2.357416073190487
  % NaNs: 0.00%
  % Zeros: 1.71%
  Unique values count: 1173829
  Shapiro-Wilk p-value: 0.0000 (Follows normal distribution: False)

Stats for Feature 'ddc':
  Min: -1.0
  Max: 1.0
  Mean: -0.2569459463678939
  Std: 0.6452857184048055
  Median: -0.35555555555555557
  25th percentile: -0.7777777777777778
  75th percentile: 0.3281748888888889
  95th percentile: 0.9333333333333333
  Skewness: 0.6661670793061407
  Kurtosis: -0.9212447378484572
  % NaNs: 0.00%
  % Zeros: 1.71%
  Unique values count: 174995
  Shapiro-Wilk p-value: 0.0000 (Follows normal distribution: False)
```

Se pueden ver algunas cosas de interés, primeramente que no hay nulos, esto es una buena noticia, significa que el preprocesado al menos numéricamente no falla y por tanto no se necesita realizar un tratamiento de nulos. También se puede ver que el porcentaje de ceros no es muy alto en general, esto indica que sí se generan valores numéricos, no sucede que una característica sea todo 0s indicando que algo se ha calculado mal. Solo hay una característica con muchos ceros que es el `hbond`, esto se debe a que la mayoría de los vértices no tienen potencial de enlace de hidrógeno, lo cual es normal, pero aún así hay un porcentaje importante de vértices con valor distinto de 0, lo cual es bueno.

En cuanto a los valores de las características, se puede ver que casi todas están entre -1 y 1, excepto `hydropathy` que está entre -0.7 y 0.7, esto es porque se ha normalizado para que esté entre -1 y 1 pero el valor máximo de hidrofobicidad en la escala de Kyte-Doolittle es 0.7, por lo tanto no se llega a 1. Aunque no debería ser muy problemático, es conveniente realizar una normalización para que todas las características estén en el mismo rango, se realiza concretamente una estandarización, que además fuerza media 0 y desviación estándar 1 para todas las características.

## 2.4. Normalización del dataset

Tras analizar el dataset se nota la necesidad de normalizar, para ello en el mismo script que preprocesa el dataset (explicado en la sección 2.2.), se puede indicar mediante el parámetro `--mode` si el dataset a preprocesar es de entrenamiento o de test / validación. Esto es importante, porque en caso de que el dataset sea de entrenamiento, se calcula para cada característica su media y desviación estándar y se almacena al final del .txt.

Aun así no se realiza ninguna modificación inmediata de los datos, es decir, la normalización no se hace efectiva durante el preprocesado, esta decisión surge por eficiencia, el preprocesado es costoso, pudiendo llevar horas en fucnión del equipo, por tanto si se aplica la normalización sobre los datos original y se decide añadir o eliminar alguna proteína de entrenamiento, habria que preprocesar todo de nuevo, siendo un malgasto de tiempo. Una posible solución es duplicar la información pero normalizada, esto no es viable, ya que agrega un overhead de almacenamiento enorme (~100-200GB).

Por tanto, la solución más coherente, es almacenar la media y desviación típica como texto y al cargar el dataset aplicar la estandarización en tiempo real, esto genera un pequeño overhead la primera vez, pero tampoco demasiado, ya que es una operación sencilla, ahorrando así mucha memoria y tiempo.

También es importante notar que para evitar fugas de información, los conjuntos de validación y test no calculan su media y desviación estándar, sino que se estandarizan con las métricas de entrenamiento al cargarse. Esto también es fundamental, la estnadarización sobre val / test se hace al cargarse en memoria, esto permite desligar el conjunto de entrenamiento de los de pruebas, porque de aplicarse la normalización directamente al calcular las métricas en el preprocesado, si se cambia tanto 1 proteína de entrenamiento como de validación o test habría que preprocesar todo de nuevo.

# 3. Core de Modern MaSIF (MMaSIF)

Ahora ya tenemos los datos preprocesados correctamente, pero todavía no hay nada sobre lo que entrenar nada, por tanto, se debe crear un sistema robusto de carga de datos y entrenamiento que permita aprovechar toda esta información, y sobre todo, la infraestructura disponible (sobre todo GPUs) para no malgastar ni recursos computacionales ni tiempo por entrenamientos ineficientes.

Todo el core de MaSIF site, es decir, aquello que es agnostico al problema concreto, ya sea MaSIF site o el de NAF, está en `/src/core/`. A continuación se irán analizando las distintas partes.

## 3.1. CNN de MaSIF

MaSIF no utiliza una CNN convencional, de hecho, en su versión original no utiliza convoluciones, sino que en su mayoría está compuesta de MLPs, sin embargo, se han realizado algunos cambios para intentar mejorar el rendimiento.

El cambio fundamental está en como se tratan las capas convolucionales, la entrada de la CNN es un conjunto de vértices que conforman un parche y dos valores ($\rho$ y $\theta$) que representan los bins radiales y angulares en lso que se dividirá el mapa polar resultante del procesado de la CNN. La salida de cada capa convolucional es precisamente una rejilla con $\rho\theta$ celdas donde cada una toma un valor por característica, es decir, se pasa de un conjunto de vértices sin estructura a una rejilla regular, sin embargo, el problema es evidente cuando se intenta introducir la salida de la primera capa convolucional a la seguna, ya no tenemos el mismo formato de entrada.

MaSIF originalmente lo soluciona de una forma un tanto "sucia", básicamente mantenen los vértices originales en sus posiciones pero eliminan las características originales de cada uno y le ponen las nuevas características abstractas obtenidas de la convolución, de forma que se conserva el formato de entrada. Aunque esto parece funcionar correctamente en su caso, tras intentar implementarlo para el problema de MaSIF site, no se obtienen buenos resultados, así que se opta por una solución más natural.

Una vez sale de la primera capa convolucional la rejilla de tamaño $\rho\theta$ no hay necesidad de volver al formato de vértices, esa rejilla es susceptible de ser procesada por una CNN convencional, es decir, se puede tratar como una imagen con $\rho\theta$ píxeles y $c$ canales (donde $c$ es el número de características), por tanto, la salida de la primera capa convolucional se puede introducir directamente a la segunda capa convolucional de forma limpia, esto se puede repetir tantas veces se quiera.

La primera capa convolucional no es una convolución normal, sino que es una capa de kernels gaussianos que determinan para cada vértice el peso de sus características para cada bin de la rejilla polar.

Para ponernos en contexto, en el código cuando se llama al forward de la CNN lo primero que se hace tras crear la variables necesarias es lo siguiente:

```python
def compute_rot(k, theta_coords, rho_coords, mask, input_feat):
    theta_adj = (theta_coords + k * 2 * torch.pi / self.n_rotations) % (2 * torch.pi)
    gauss_activations = self.kernels(rho_coords, theta_adj) 
    gauss_activations = gauss_activations * mask.unsqueeze(2)   

    if self.mean_gauss_activation:
        gauss_activations /= (gauss_activations.sum(dim=1, keepdim=True) + self.eps)

    gauss_desc = (gauss_activations * input_feat.unsqueeze(-1)).sum(dim=1)

    return gauss_desc

if rotate:
    for k in range(self.n_rotations):
        gauss_desc = checkpoint(compute_rot, torch.tensor(k, device=device), theta_coords, rho_coords, mask, input_feat, use_reentrant=False)
        all_desc.append(gauss_desc)
else:
    gauss_desc = compute_rot(torch.tensor(0, device=device), theta_coords, rho_coords, mask, input_feat)
    all_desc.append(gauss_desc)
```

La función `compute_rot` es fundamenteal, por como se procesan las proteínas, no hay una rotación canónica, es decir, que prodrían venir rotadas, y eso cambiaría el resultado, para garantizar invarianza rotacional se debe procesar una misma proteína varias veces, cada una con una rotación diferente, después se hace un max pooling de todos los resultados.

Al comienzo se define la función que calcula cuanto deben rotar las coordenadas angulares de cada vértice para cada rotación, esto se hace con la fórmula:

$$\theta_{adj} = (\theta + k \cdot \frac{2\pi}{n_{rotations}}) \mod 2\pi$$

donde $\theta$ son las coordenadas angulares originales de cada vértice, $k$ es el número de rotación actual (de 0 a $n_{rotations}-1$) y $n_{rotations}$ es el número total de rotaciones que se quieren aplicar. Esta fórmula asegura que las coordenadas angulares se roten de forma uniforme alrededor del círculo, y el módulo garantiza que las coordenadas permanezcan dentro del rango de 0 a $2\pi$.

Esa cantidad de rotación se introduce en los kernels gaussianos (explicados en la siguiente sección) que devuelven un peso para cada vértice y cada característica, es importante notar que no es un único peso por vértice, esto nos permite aprender distintos pesos para distintas características, ya que no todas tienen que comportarse igual en función de la distancia.

Después se multiplican las activaciones por la máscara de vértices válidos, de forma que solo quedan aquellos valores de vértices cuya máscara es 1 (válidos), finalmente se obtiene el descriptor gaussiano multiplicando las características de entrada (5 por vértice), por los pesos gaussianos (5 por vértice). Se llama descriptor gaussiano a un tensor de dimensionalidad ($B$, n_feat, n_gauss), donde $B$ es el tamaño del batch, $n_feat$ el número de características y $n_gauss=\rho\theta$, es decir, para cada parche procesado se obtiene para cada característica un mapa polar con $\rho\theta$ celdas, esto es precisamente lo que se habia explicado que queriamos como salida de la primera convolución.

Una vez se obtiene este descriptor, hay 2 posibilidades, que solo queramos 1 capa convolucional o que haya más capas convolucionales. Si solo hay una el descriptor se prcesa con MLPs, pero hay 2 formas de hacerlo, se puede utilizar un único MLP que recibe para cada parche un array de $n_feat*n_gauss$ valores, es decir, todo el descriptor en forma de array y lo mezcla, sacando un único descriptor de una dimensión arbitraria (hiperparámetro), esto se denomina mezcla temprana porque se pierde la información separada de cada característica, en su lugar se mezcla todo antes de sacar la información de la CNN obteniendo un único descriptor que resume todas las características, esto asume que ninguna característica destaca demasiado por sí sola y que es la mezcla de todas la que contiene información relevante.

Otra opción es que haya un MLP por caracterísica, de forma que la salida ya no es un único descriptor, sino uno por característica de dimensionalidad arbitraria, esto se denomina procesamiento separado, porque se mantiene la información de cada característica por sepadado. Esta opción asume que las características sí son relevantes por sí solas y que no es conveniente perder esa información demasiado pronto.

En caso de que haya más capas convolucionales simplemente se pasan las rejillas por capas Conv2D tradicionales, las mismas variantes que se daban con los MLPs se dan ahora, se puede mezclar todo en un único conv2D o mantener un conv2D por característica, en función de si queremos mezcla temprana o procesamiento separado.

La salida de la CNN en todo caso es o bien un descriptor del aprche en caso de mezcla temprana o un descriptor por característica para cada parche con procesamiento separado.

# 3.2. Kernels gaussianos

El papel de los kernels gaussianos ya ha sido explicado en la sección anterior, pretenden pasar de vértices en un mapa polar a una rejilla de tamaño $\rho\theta$, para ello se necesita $\rho\theta n_feats * 2$ kernels gaussianos, es decir, dos por característica por bin del mapa.

Hay 2 porque hay un kernel gaussiano para las coordenadas radiales y otro para las coordenadas angulares, ambos se multiplican para obtener el peso final de cada vértice para cada bin del mapa polar. A continuación se muestra el código de los kernels:

```python
        gauss_rho   = torch.exp(- (rho   - self.mu_rho  [None, None, :]) ** 2 / (self.sigma_rho  [None, None, :] ** 2 + self.eps))

        delta_theta = theta - self.mu_theta[None, None, :]
        delta_theta = (delta_theta + torch.pi) % (2 * torch.pi) - torch.pi
        gauss_theta = torch.exp(- delta_theta ** 2 / (self.sigma_theta[None, None, :] ** 2 + self.eps))

        return gauss_rho * gauss_theta
```

Cada kernel gaussiano devuelve un peso, para ello dispone de un centro $\mu$ y una desviación típica $\sigma$, el peso se calcula con la fórmula de la función gaussiana:

$$G(x) = \exp\left(-\frac{(x - \mu)^2}{\sigma^2 + \epsilon}\right)$$

donde $x$ es la coordenada del vértice (radial o angular), $\mu$ es el centro del kernel gaussiano, $\sigma$ es la desviación típica que controla el ancho del kernel y $\epsilon$ es un pequeño valor para evitar divisiones por cero.

Lo primero que se hace es calcular el peso gaussiano para las coordenadas radiales ($\rho$), después se calcula el peso gaussiano de las coordenadas angulares ($\theta$), para esto se calcula primero la diferencia entre las coordenadas angulares del vértice y el centro del kernel, esta diferencia se ajusta para que esté en el rango de $[-\pi, \pi]$ para garantizar que se calcule la distancia angular mínima. Finalmente, se devuelve el producto de ambos pesos gaussianos, lo que da como resultado el peso final de cada vértice para cada bin del mapa polar.

## 3.3. Poolers

Ahora se describen los distintos poolers que se han implementado para procesar la salida de la CNN. En general un pooler es un módulo que toma $N$ entrada de dimensión $D$ y proporciona una única salida de dimensión $D$.

### 3.3.1. Max Pooling

El max pooling es uno de los poolings más sencillos, no tiene parámetros, simplemente toma el valor máximo de cada característica a lo largo de las $N$ entradas, formalmente:

$$y_j = \max_{i=1}^{N} x_{ij}$$

En el código se define como:

```python
return input.max(dim=0)[0]
```

Es decir, del tensor de entrada de forma ($N$, $D$) se toma el máximo a lo largo de la dimensión 0 (las $N$ entradas) para cada una de las $D$ características, devolviendo un tensor de salida de forma ($D$). el $[0]$ es porque el método `max` devuelve tanto los valores máximos como los índices de esos valores, pero solo nos interesan los valores máximos.

### 3.3.2. LSE Pooling

El LSE (Log-Sum-Exp) pooling es una generalización del max pooling que introduce un parámetro de temperatura $t$ para controlar la suavidad del pooling. La fórmula es la siguiente:

$$y_j = \frac{1}{t} \log\left(\sum_{i=1}^{N} \exp(t \cdot x_{ij})\right)$$

En general, cuando $t$ es grande, el LSE pooling se aproxima al max pooling, ya que el término con el valor máximo dominará la suma. Cuando $t$ es pequeño, el LSE pooling se aproxima al average pooling, ya que todos los términos contribuirán de manera más uniforme a la suma. En el código se define como:

```python
temp = torch.clamp(self.temperature, min=1e-3, max=10.0)
return (1 / temp) * torch.logsumexp(temp * input, dim=0)
```

Donde $temp$ es un parámetro aprendible que se clampa para evitar valores extremos, y `torch.logsumexp` es una función que calcula de manera numéricamente estable el logaritmo de la suma de exponentes, lo que evita problemas de overflow cuando los valores de entrada son grandes. Al igual que con el max pooling, se toma la suma a lo largo de la dimensión 0 (las $N$ entradas) para cada una de las $D$ características, devolviendo un tensor de salida de forma ($D$).

### 3.3.3. Gmean Pooling

El Gmean (Geometric Mean) pooling es otro tipo de pooling que calcula la media geométrica de las entradas para cada característica. La fórmula es la siguiente:

$$y_j = \left(\prod_{i=1}^{N} x_{ij}\right)^{\frac{1}{N}}$$

En el código se define como:

```python
p = torch.clamp(self.p, min=1e-3)
clamped = torch.clamp(input, min=1e-6)
return (clamped ** p).mean(dim=0) ** (1 / p)
```

Donde $p$ es un parámetro aprendible que se clampa para evitar valores extremos, y `torch.clamp` se utiliza para evitar valores de entrada cercanos a cero que podrían causar problemas numéricos al calcular la media geométrica. Se eleva cada entrada a la potencia $p$, se calcula la media a lo largo de la dimensión 0 (las $N$ entradas) para cada una de las $D$ características, y finalmente se toma la raíz $p$-ésima para obtener el resultado final.

### 3.3.4. Attention Pooling

El Attention pooling se presenta en el paper de [Ilse et al., 2018](https://arxiv.org/abs/1802.04712) como una forma de aprender a asignar pesos a cada entrada para cada característica, de forma que se pueda dar más importancia a ciertas entradas en función de su relevancia para la tarea.

El objetivo de este pooling es dar capacidad al modelo de aprender a enfocarse en las partes más relevantes de la entrada, sin embargo, para nuestro caso tiene una desventaja clara y es que es un pooling invariante a permutaciones, es decir, que no tiene en cuenta el orden de las entradas, lo cual puede ser problemático si el orden de las entradas tiene algún significado, como es el caso de los vértices de un parche, donde la posición relativa de cada vértice puede ser importante para determinar su relevancia. Esto se intetnará solucionar con otros mecanismos de regularización, pero es una limitación a tener en cuenta. El código de este pooling se define como:

```python
self.attention_V = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh()
        )
self.attention_U = nn.Linear(hidden_dim, 1)
self.attention_w = nn.Parameter(torch.tensor(float(init_w)))

...

a_V = self.attention_V(input)
a_U = self.attention_U(a_V)
a = F.softmax((self.attention_w * a_U).tanh(), dim=0)

if self.return_attention:
    return torch.mm(a.transpose(1, 0), input).squeeze(0), a.squeeze(1)

return torch.mm(a.transpose(1, 0), input).squeeze(0)
```

Respeta la definición por parte de Ilse et al., 2018, donde primero se aplica una capa `attention_V` que es una capa lineal con una activación `tanh`, después se aplica una capa lineal `attention_U` que devuelve un único valor por entrada, este valor se multiplica por un peso aprendible `attention_w` y se aplica una función `tanh` para obtener los logits de atención, finalmente se aplica una función `softmax` para obtener los pesos de atención normalizados, y se devuelve la suma ponderada de las entradas utilizando estos pesos de atención. El pooler permite devolver no solo el resultado del pooling sino también los pesos de atención, que pueden ser de relevancia para la interpretación de resultados.

### 3.3.5. Graph Attention Pooling

El Graph Attention pooling es una variante del Attention pooling que introduce una estructura de grafo para modelar las relaciones entre las entradas. En lugar de asignar pesos a cada entrada de forma independiente, este pooling utiliza una GNN (Graph Neural Network) para generar un descriptor resultado del pooling y unos pesos de atención. Es con diferencia el pooling más complejo de todos, tiene una gran cantidad de hiperparámetros, pero también es el que más expresividad proporciona. 

En este pooling los distintos parches son los vértices del grado y las aristas se definen en función de la cercanía entre parches.

A continuación se define que parámetros relevantes hay en este pooling:

- `graph_type`. Esto es fundamental, como se define el grafo, hay que decidir como se unen los parches (Vértices) entre sí, se puede hacer de varias formas:

    - `KNN`, se une cada parche con sus `N` vecinos más cercanos, donde `N` sería un hiperparámetro a optimizar.

    - `Geodesic_radius`, se unen los parches cuya distancia geodésica entre ellos es menor a un cierto umbral `R`, donde `R` sería un hiperparámetro a optimizar. Aquí no hay límite de vértices por parche.

- `hidden_dim`. Cada capa de la GNN proporciona un nuevo descriptor para cada parche, este parámetro controla la dimensionalidad de ese descriptor, es un hiperparámetro a optimizar.

- `n_gnn_layers`. El número de capas de la GNN, es decir, el número de veces que se actualizan los descriptores de cada parche utilizando la información de sus vecinos. Es un hiperparámetro a optimizar. Un número muy grande podría provocar over smoothing, es decir, que los descriptores de los parches se informan tanto entre ellos que todos se vuelven muy similares.

- `heads`. Las GNN usan cabezas de atención, este parámetro controla el número de cabezas de atención que se utilizan en cada capa de la GNN, es un hiperparámetro a optimizar. Un número muy grande podría provocar overfitting, ya que el modelo podría aprender a asignar pesos de atención muy específicos para cada parche, lo que podría no generalizar bien a nuevos datos.

- `use_gatv2`. Las GNN pueden usar el mecanismo de atención original de [Velickovic et al., 2018](https://arxiv.org/abs/1710.10903) o el mecanismo de atención mejorado de [Brody et al., 2022](https://arxiv.org/abs/2205.12621), este parámetro controla cual de los dos mecanismos se utiliza, es un hiperparámetro a optimizar. El mecanismo de atención mejorado de Brody et al., 2022, introduce una función de activación adicional y una normalización para mejorar la capacidad de aprendizaje del modelo, pero también introduce más complejidad, por lo que no siempre es la mejor opción.

- `use_edge_attr`. Las GNN pueden utilizar atributos de las aristas para mejorar la capacidad de modelado de las relaciones entre los parches, este parámetro controla si se utilizan o no estos atributos, es un hiperparámetro a optimizar. En nuestro caso se utilizan como atributos de las aristas las distancias geodésicas entre los parches, lo que puede proporcionar información relevante sobre la proximidad entre ellos.

- `distance_encoding`. La forma de codigicar la distancia en caso de utilizarla en las aristas es relevante, se diferencia dos formas:

 - `inverse`. Se codifica la distancia como el inverso de la distancia geodésica, es decir, $d_{ij} = \frac{1}{dist_{ij} + \epsilon}$, donde $dist_{ij}$ es la distancia geodésica entre los parches $i$ y $j$, y $\epsilon$ es un pequeño valor para evitar divisiones por cero. Esta codificación hace que los parches más cercanos tengan un valor de atributo de arista más alto, lo que puede ayudar a la GNN a enfocarse en las relaciones más cercanas.

 - `rbf`. Se codifica la distancia utilizando funciones de base radial (RBF), es decir, $d_{ij} = \exp\left(-\frac{(dist_{ij} - \mu_k)^2}{\sigma^2 + \epsilon}\right)$, donde $\mu_k$ son centros predefinidos para las funciones RBF, $\sigma$ es un parámetro que controla el ancho de las funciones RBF, y $\epsilon$ es un pequeño valor para evitar divisiones por cero. Esta codificación permite capturar relaciones más complejas entre los parches, ya que no solo se enfoca en los parches más cercanos, sino que también puede capturar relaciones a diferentes escalas de distancia.
    
- `rbf_kernels`. En caso de utilizar la codificación RBF para las distancias, este parámetro controla el número de funciones RBF que se utilizan para codificar la distancia, cada kernel RBF tiene un centro $\mu_k$ diferente, lo que permite capturar relaciones a diferentes escalas de distancia, es un hiperparámetro a optimizar. Un número muy grande podría provocar overfitting, ya que el modelo podría aprender a asignar pesos de atención muy específicos para cada parche en función de su distancia, lo que podría no generalizar bien a nuevos datos.

- `attention_hidden_dim`. Tras pasar la entrada por la GNN se obtiene un descriptor por parche, cada descriptor se pasa por un MLP que pasa de la dimensionalidad de salida de la GNN a una dimensionalidad arbitraria, la definida por este parámetro y finalmente a un único valor, que será la atención.

- `undirected`. Las aristas del grafo pueden ser dirigidas o no dirigidas, es decir, que si el parche $i$ es vecino del parche $j$, el parche $j$ también es vecino del parche $i$, esto se controla con este parámetro, es un hiperparámetro a optimizar. En general, las aristas no dirigidas pueden proporcionar una mejor capacidad de modelado de las relaciones entre los parches, ya que permiten que la información fluya en ambas direcciones, lo que puede ser beneficioso para capturar relaciones simétricas entre los parches. Sin embargo, también pueden introducir más complejidad y aumentar el riesgo de overfitting, especialmente si el número de vecinos por parche es alto.

- `add_self_loops`. En las GNN es común añadir aristas de auto-bucle, es decir, que cada parche es vecino de sí mismo, esto permite que la información de cada parche se mantenga en el proceso de actualización de los descriptores, este parámetro controla si se añaden o no estas aristas de auto-bucle, es un hiperparámetro a optimizar. Añadir aristas de auto-bucle puede mejorar la capacidad del modelo para mantener la información relevante de cada parche, pero también puede introducir más complejidad y aumentar el riesgo de overfitting, especialmente si el número de vecinos por parche es alto.

Todos estos parámetros, con sus variantes se deben optimizar para usar correctamente este pooling, además, hay que tener en cuenta que hay que generar los grafos y mantenerlos en memoria, lo cual es profundamente costoso. En general el código de este pooler es mucho más sucio por el manejo de grafos, la parte relevante es:

```python
x = input
for conv in self.gnn_layers:
    if edge_attr is None:
        x = conv(x, edge_index)
    else:
        x = conv(x, edge_index, edge_attr=edge_attr)
    x = F.elu(x)
    x = self.dropout(x)

att_scores = self.att_mlp(x).squeeze(-1)
attention  = F.softmax(att_scores, dim=0)
pooled     = torch.sum(attention.unsqueeze(1) * input, dim=0)

if self.return_attention:
    return pooled, attention
return pooled
```

Aquí se puede ver que la entrada `x` se pasa por todas las capas convolucionales, entre cada capa se utiliza una función de activación `elu` que se ha demostrado más efectiva que `relu` en GNNs.

## 3.4. Nomenclatura de los modelos

La nomenclatura de los modelos se define de la siguiente forma:

1. El nombre del modelo comienza siempre con `MIL`.

2. A continuación, puede aparecer un `S` o no, en caso de aparecer, significa `Separated`, es decir, que se aplica el procesamiento separado, si no aparece es que se aplica mezcla temprana.

3. A continuación, aparece el tipo de MIL que se utiliza, puede ser `Embedding`, `Instance` o `Hybrid`.

4. Finalmente aparece el tipo de modelo que realiza la mezcla de descriptores, en general será `MLP` o `GNN`, aunque podrían aparecer otros tipos de modelos en función de la experimentación.

Esta es la nomenclatura general, por ejemplo MILSEmbeddingGNN, significa que el modelo utiliza procesamiento separado, es decir, un descriptor por característica, el tipo de MIL es Embedding, es decir, que se obtiene un descriptor global de la proteína a partir de los descriptores de cada parche, y el tipo de pooler utilizado para obtener ese descriptor global es una GNN con atención.

Hay modelos que se salen de esta nomenclatura, en esos casos se especificará en que consisten los modelos.

## 3.5. Modelos

En esta sección se describen los distintos modelos que se han implementado para el problema de MaSIF site, En la siguiente sección se describirá la metodología de experimentación y optimización de hiperparámetros, mostrando resultados de los distintos experimentos.

### 3.5.1. MIL Embedding

Este paradigma de MIL consiste en generar un descriptor a nivel de cada parche, después mediante una operación de Pooling se obtiene un descriptor a nivel de proteína, el cual se procesa (generalmente con un MLP) obteniendo un valor de predicción.

Esta aproximación se centra en detalles generales de toda la proteína, no es capaz de ver los detalles finos de cada parche para la predicción ya que los pierde al crear el descriptor global.

Este paradigma tiene una limitación específica para nuestro proyecto concreto, y es que a nosotros nos interesa saber qué parches de la proteína son los que afectan a la predicción positiva de una proteína, de forma que se pueda hipotetizar sobre la naturaleza de NAF, sin embargo, en este paradigma no se proporciona una métrica o logit a nivel de parche, por tanto, se depende del pooler para obtener un valor por parche que nos diga la importancia para la predicción final. Esto hace que solo se puedan usar poolers que proporcionen un vector de atención.

#### 3.5.1.1. MILSEmbeddingGNN

Este modelo busca explorar la hipótesis de MIL Embedding, es decir, ver si a través de un resumen global de la proteína se pueden obtener buenos resultados. Además se utiliza un pooler de tipo Graph Attention Pooling, para intentar extraer la máxima información de los descriptores de los parches.

### 3.5.2. MIL Instance

En este paradigma de MIL, en lugar de generar un descriptor global de la proteína, se generan descriptores a nivel de parche, y se obtiene una predicción para cada parche, después se aplica un pooling sobre las predicciones de cada parche para obtener la predicción final a nivel de proteína.

Este paradigma se centra en los detalles finos de cada parche, ya que se obtiene una predicción a nivel de parche, lo que permite identificar qué parches son los más relevantes para la predicción final.

#### 3.5.2.1. MILInstanceMLP

Este modelo busca explorar la hipótesis de MIL Instance, es decir, ver si a través de predicciones a nivel de parche se pueden obtener buenos resultados. Además se utiliza la mezcla temprana, es decir, se mezcla toda la información de las características antes de obtener la predicción a nivel de parche, esto se hace para evitar perder información relevante de cada característica por separado, ya que en este paradigma es importante mantener la información de cada parche por separado para obtener una predicción a nivel de parche.

#### 3.5.2.3. MILSInstanceMLP

Este modelo es similar al anterior, pero en lugar de utilizar mezcla temprana, se utiliza procesamiento separado, es decir, se obtiene un descriptor por característica para cada parche, y se obtiene una predicción por característica para cada parche, después se mezcla toda la información de las características para obtener la predicción final a nivel de parche. Esto se hace para mantener la información de cada característica por separado el mayor tiempo posible, ya que en este paradigma es importante mantener la información de cada parche por separado para obtener una predicción a nivel de parche.

#### 3.5.2.2. MILSFeatureExpertMLP

Este modelo se sale de la nomenclatura general, la parte de `FeatureExpert` se refiere a que se realizan predicciones a nivel de característica. Para comprenderlo primero se debe saber como funcionan los modelos mencionados hasta ahora:

- En los modelos que utilizan procesamiento separado (los que tienen `S` en el nombre), cada parche tiene un descriptor por característica, sin embargo, para obtener un único descriptor por parche, se mezclan los descriptores de características con un modelo (MLP o GNN en el nombre), esto genera un único descriptor por parche, es decir, en este punto se mezclan todas las características.

- En los modelos que aplican la mezcla temprana (los que no tienen `S` en el nombre), cada parche tiene un único descriptor que mezcla toda la información de las características, es decir, se pierde la información de cada característica por separado desde el principio.

Este modelo busca explotar aún más la hipótesis de que cada característica es relevante por sí sola, para ello obtiene un descriptor por característica para cada parche, y en vez de mezclarlos en un único descriptor, genera un predicción para cada característica para cada parche, es decir, cada parche ahora tiene 5 predicciones obtenidos a partir del descriptor de cada característica. Para obtener una predicción a nivel de parche hay que mezclar estas predicciones de cada característica, para ello un MLP recibe los descriptores de todas las características y los transofrma en un peso por característica, multiplicando cada predicción de característica por su peso y sumando se obtiene la predicción de cada parche. Una vez se tiene una predicción con parche se aplica un pooling para obtener la predicción a nivel de proteína.

Lo que se espera es que como la predicción a nivel de parche se hace con las 5 características por separado, mejore el rendimiento del modelo tanto a nivel de parche como a nivel de proteína.

#### 3.5.2.4. MILSInstanceGNN

Este modelo es igual que `MILSInstanceMLP`, pero en vez de mezclar las predicciones de cada característica con un MLP, se utiliza una GNN, esto se hace para intentar extraer la máxima información de las relaciones entre los parches a la hora de mezclar las predicciones de cada característica, ya que la GNN permite modelar estas relaciones de forma más compleja que un MLP.

### 3.5.3. MIL Hybrid

En este paradigma se intentan combinar las bondades de los dos paradigmas anteriores, es decir, se genera tanto una predicción como un descriptor a nivel de parche, con esto se puede generar una predicción a nivel de proteína y un descriptor a nivel de proteína, con estos dos valores se espera obtener una predicción final más informada y por tanto más precisa.

#### 3.5.3.1. MILHybridMLP

Equivalente a `MILInstanceMLP`, pero aplicando el paradigma `MIL Hybrid`, no tiene mayor interés repetir la explicación.

#### 3.5.3.2. MILSHybridMLP

Equivalente a `MILSInstanceMLP`, pero aplicando el paradigma `MIL Hybrid`, no tiene mayor interés repetir la explicación.

## 3.6. Decisiones de diseño.

En esta sección se explicarán ciertas decisiones de diseño tomadas a lo largo del desarrollo de los modelos, que no se han explicado en las secciones anteriores, pero que son relevantes para entender el funcionamiento de los modelos y la metodología de experimentación.

### 3.6.1. Función de pérdida

En general, durante toda la experimentación se utiliza como función de pérdida `BCE` (Binary Cross Entropy), que se aplica sobre la predicción a nivel de proteína, la fórmula de la función es:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(p_i) + (1 - y_i) \log(1 - p_i) \right]$$

Esta proporciona un mayor error cuanto más equivocada está la predicción respecto al valor real. Se experimentará con otras funciones de pérdida en algunos experimentos (se indicará), pero en general siempre se usará esta a no ser que se diga lo contrario.

### 3.6.2. Regularización

En algunos experimentos se hará uso de técnicas de regularización, en general `Weight Decay` (L2 regularization), se aplica siempre variando el coeficiente de este (cuanta penalización aplica).

También se probarán otras regularizaciones personalizadas, a continuación se decriben algunas:

- Regularización a nivel de descriptor de proteína. La idea es que como los descriptores de proteína son resumenes muy comprimidos de las mismas, proteínas que presenten NAF deberían tener resumenes similares, y proteínas que no presenten NAF deberían tener resumenes diferentes. Por tanto esta regularización mide la distancia a pares entre proteínas con NAF y penaliza cuanto mayor sea la distancia, también penaliza si proteínas sin NAF tienen descriptores muy similares.

- Regularización a nivel de descriptor de parche. La idea es que las propiedades buscadas no se presentan en un átomo o vértice de la proteína, sino que se presentan en zonas, cada zona ocupa varios parches, intentando buscar que el modelo tenga en cuenta los parches de su alrededor se penaliza si dos parches muy cercanos tienen descriptores muy diferentes, esto significaría que el modelo ha aprendido que dos parches cercanos son radicalmente distintos, lo cual es improbable. Esta regularización es de especial interés con el Attention pooling sin grafos, ya que es una forma de guiar al modelo a que parches cercanos tengan descriptres similares y así el pooling tenga en cuanta la geometría de la proteína.

### 3.6.3. Función de activación

En general, durante todos los experimentos se utilizará `ReLU` como función de activación, al final es posible que se experimente con otras, pero en general siempre se usa `ReLU`, la elección de esta función no se hace mediente experimentación sino que se asume como una buena función por defecto por ser buena en general.

### 3.6.4. Temperatura sobre logits

En algunos modelos se ha detectado que los logits proporcionados para los aprches son muy altos, haciendo que la pasarlos por la función `sigmoide` para pasar de logit a probabilidad siempre se obtenga probabilidad 1, esto se denomina saturación de sigmoide, la forma de evitarlo es trabajar directamente con logits, pero también se puede dividir cada logit por un valor `T` denominado `temperatura`. Este además se convierte en un parámetro aprendible para que el modelo pueda escalar los logits de forma dinámica.

# 4. Experimentación

En esta sección se describirá la metodología de experimentación, es decir, cómo se han optimizado los hiperparámetros de los modelos, qué métricas se han utilizado para evaluar el rendimiento de los modelos, y se mostrarán los resultados obtenidos en los distintos experimentos realizados.

# 4.1. Metodología de optimización de hiperparámetros

# 4.1.1. Espacio de hiperparámetros

Los modelos suelen tener una gran cantidad de hiperparámetros a optimizar, algunos de ellos ya han sido mencionados en la sección de modelos. Además cada modelo tiene sus propios hiperparámetros específicos, uno de ellos es el tipo de pooling que a su vez puede tener aún más hiperparámetros. Si no se tiene cuidado el espacio de búsqueda su vuelve tan grande que es imposible de explorar, de hecho, incluso fijando algunos hiperparámetros a valores aceptables para reducir el espacio de búsqueda, aplicar un grid search es computacionalmente inviable, por poner una referencia, si hay 1000 posibles combinaciones de hiperparámetros y cada entrenamiento tarda 1 hora, eso serían 1000 horas, es decir 41 días para un único experimento, eso es completamente inviable. Además con 1 hora por entrenamiento, a una media de 4 minutos por época, es serían 15 épocas por entrenamiento, ese número de épocas no permite al modelo converger de forma adecuada.

El objetivo de los experimentos es crear un espacio de hiperparámetros lo suficientemente pequeño para que mediante muestreo aleatorio se pueda conseguir una representación estadísticamente relevante del comportamiento de los hiperparámetros, es decir, que se puedan sacar conclusiones sobre qué hiperparámetros son relevantes para el rendimiento del modelo y cuáles no, sin necesidad de explorar exhaustivamente todo el espacio de búsqueda. Es posible que algunos hiperparámetros no tengan su valor óptimo dentro del espacio de búsqueda inicial, pero eso se verá gráficamente.

Además en cada experimentación podremos ir descartando valores, haciendo el espacio de hiperparámetros más pequeño, fijando algunos valores y en una situación ideal llegando a un espacio de búsqueda lo suficientemente pequeño como para hacer un grid search.

# 4.1.2. Algoritmo de optimización

El software de optimización utilizado es Optuna. Esta libre´ria se basa en la optimización de hiperparámetros con muestras aleatorias, pero con una estrategia de muestreo inteligente que se basa en la construcción de un modelo probabilístico del rendimiento del modelo en función de los hiperparámetros, y utiliza este modelo para seleccionar los hiperparámetros a probar en cada iteración. Esto permite explorar el espacio de búsqueda de forma más eficiente que un muestreo aleatorio puro, ya que se enfoca en las regiones del espacio de búsqueda que tienen más probabilidades de contener los hiperparámetros óptimos.

# 4.1.3. Métricas relevantes

Para decidir qué métricas son relevantes lo primero es concretar que todos los conjuntos de datos están balanceados.

La métrica que se ha decidido como principal es el AUROC (Area Under the Receiver Operating Characteristic Curve), esta métrica es relevante porque proporciona una medida de la capacidad del modelo para discriminar entre las clases positivas y negativas, independientemente del umbral de decisión utilizado. Un AUC-ROC de 0.5 indica que el modelo no tiene capacidad de discriminación (equivalente a una clasificación aleatoria), mientras que un AUC-ROC de 1.0 indica una discriminación perfecta.

No hay que confundir la capacida de discriminación que proporciona AUROC con la cantidad de veces que acierta el modelo, de hecho, se verá que en muchas ocasiones un AUROC de ~0.7 irá acompañado de un accuracy de ~0.5, eso quiere decir que el umbral de decisión no se ha ajustado correctamente y que sedeberá modificar a posteriori para optimizar las métricas.

También se tendrá en cuenta Kappa, que es una métrica que mide el acuerdo entre las predicciones del modelo y las etiquetas reales, ajustando por el acuerdo que se esperaría por azar. Un valor de Kappa de 1 indica un acuerdo perfecto, mientras que un valor de 0 indica un acuerdo no mejor que el azar. Esta métrica es relevante porque proporciona una medida de la calidad de las predicciones del modelo, teniendo en cuenta el desequilibrio de clases.

Finalmente se muestran también métricas básicas como accuracy, recall o F1 a modo de referencia, pero en general no se tienen en cuenta para toma de decisiones, aunque se verá que Kappa y AUROC alto suelen implicar F1 alto y por tanto accuracy y precision altos.

# 4.2. Resultados

## 4.2.1. MILInstanceMLP

### 4.2.1.1. Experimento 1.

Este es el experimento inicial, se prueba hiperparámetros básicos, en concreto:

- `dropout`. Rango 0 - 0.3
- `emb_dim`. Dimensión del descriptor de cada parche, rango 20 - 140
- `fcs_dim`. Dimensión de las capas MLP que obtiene la predicción a nivel de parche, rango 20 - 140
- `pooling_type`. Tipo de pooling, `max`, `lse`, `gmean` o `attention`.
- `learning_rate`. Rango 1e-4 - 7e-3
- `rho`. Rango 6 - 16
- `theta`. Rango 2 - 6
- `weight_decay`. Rango 1e-4 - 1e-2

Se realizaron 62 experimentos, cada uno paró por condición de early stopping así que todos convergieron. El mejor consiguió un AUROC de 0.6946 en validación.

## 4.2.2. SInstnaceMLP

### 4.2.2.1. Experimento 1.

En este experimento el objetivo es ver si el comportamiento de la versión con procesamiento separado es mejor que la versión con mezcla temprana. Se modifican hiperparémtros básicos.

- `n_cnn_mlp_layers`. Número de capas del MLP que obtiene el descriptor de cada característica en la CNN. Rango 1 - 3
- `pooling_type`. Tipo de pooling, `max`, `lse`, `gmean` o `attention`.
- `rho`. Rango 6 - 16
- `theta`. Rango 2 - 6

Parece que una CNN de 2 capas proporciona mejores resultados, el mejor pooling es attention con diferencia. La gráfica de Rho está demasiado ruidosa, la de theta tiende a aumentar AUROC si theta aumenta.

Se realizaron 83 experimentos, cada uno paró por condición de early stopping así que todos convergieron. El mejor consiguió un AUROC de 0.7509 en validación.

### 4.2.2.2. Experimento 2.