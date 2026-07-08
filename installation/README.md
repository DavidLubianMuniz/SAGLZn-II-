# Instalación de MaSIF modernizado

Este apartado detalla los pasos realizados por el script de instalación ubicado en `installation/install.sh`, solo es necesario leer este apartado si se desea comprender como funciona el script de instalación o si se quiere instalar el software manualmente por fallos en el script automático.

A continuación se detallan los distintos pasos realizados para la instalación de MaSIF modernizado. Los apartados son:

- [1. Instalar Miniconda](#1-instalar-miniconda)
- [2. Crear y Activar el Entorno](#2-crear-y-activar-el-entorno)
- [3. Instalación de dependecias](#3-instalación-de-dependecias)
    - [3.1. Instalar dependencias iniciales a través de conda](#31-instalar-dependencias-iniciales-a-través-de-conda)
    - [3.2. Instalación de Reduce2 (chem_data)](#32-instalación-de-reduce2-chem_data)
    - [3.3. Instalación de APBS](#33-instalación-de-apbs)
- [4. Creación de las variables de entorno](#4-creación-de-las-variables-de-entorno)
- [5. Instalación de librerías de Python](#5-instalación-de-librerías-de-python)
## 1. Instalar Miniconda

Miniconda se usa para crear un entorno virtual. Es muy recomendable para evitar conflictos entre librerías y versiones de Python, además la instalación de dependencias se hace en gran parte con comandos `conda`. El script ejecuta:

```bash
if [ -d "$HOME/miniconda3" ]; then
  echo "Miniconda already installed in $HOME/miniconda3."
else
  echo "Installing Miniconda..."
  cd ~
  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
  bash miniconda.sh -b -p $HOME/miniconda3
  source $HOME/miniconda3/etc/profile.d/conda.sh
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
  rm miniconda.sh
  echo "Miniconda installed."
fi
```

Primerose comprueba si conda está instalado en `$HOME/miniconda`, si no lo está se descarga el instalador (wget) y se ejecuta. El comando source permite cargar conda en la terminal actual y será necesario ejecutarlo cada vez que se abra una nueva terminal.

Conda obliga a aceptar sus términos de servicio, por tanto se ejecutan los comandos `conda tos accept ...` para aceptarlos, finalmente se elimina el instalador.

## 2. Crear y Activar el Entorno

Una vez instalado conda se debe crear un entorno aislado para MaSIF modernizado. Para ello se ejecuta la siguiente secuencia de comandos:

```bash
source $HOME/miniconda3/etc/profile.d/conda.sh

cd $HOME/modern_masif

if conda env list | grep -q "modern_masif"; then
  echo "Env modern_masif already exists."
else
  conda create -n modern_masif python=3.12 -y
fi

conda activate modern_masif
```

Se carga conda en la terminal actual (source), se sitúa en la raíz del repositorio y se comprueba si el entorno `modern_masif` ya existe, si no es así se crea con Python 3.12. Tras crearlo se activa el entorno, de esta forma todo lo que se instale a partir de ahora se hará en este entorno aislado.

## 3. Instalación de dependecias

La mayor parte del esfuerzo de la instalación se centra en instalar todas las dependencias necesarias para que MaSIF modernizado funcione correctamente. Hay algunas dependencias que son software externo que hay que descargar e instalar manualmente, pero la mayor parte son librerías de Python que se instalan con pip y conda.

En las siguientes subsecciones se detallan los pasos necesarios para instalar todas las dependencias.

### 3.1. Instalar dependencias iniciales a través de conda

Algunas de las librerías y software necesario como pymeshlab, biopython, pdb2pqr y similares solo se pueden instalar a través de conda, pues en determinados SO con pip no funciona correctamente. Por tanto, se instalan primero estas dependencias con el siguiente comando:

```bash
conda install -c conda-forge pdb2pqr=3.6.1 pymeshlab=2025.7 biopython libglu libopengl zstd -y || (echo "Basic packages install failed" && exit 1)
conda install anaconda::mpfr -y || (echo "mpfr install failed" && exit 1)

echo "Basic conda packages installed."
```

### 3.2. Instalación de Reduce2 (chem_data)

Reduce2 es una versión más moderna de Reduce, el software necesario para añadir hidrógenos a las proteínas. Se instala a través de un fichero `.conda` que se descarga desde el repositorio oficial de cctbx_project. El comando para descargar e instalar Reduce2 es el siguiente:

```bash
if [ ! -e $HOME/tmp/chem_data.conda ]; then
  mkdir -p $HOME/tmp
  wget https://github.com/cctbx/cctbx_project/releases/download/v2025.12/chem_data-2025.12-pyhe0d8492_0.conda -O $HOME/tmp/chem_data.conda || (echo "Wget chem_data failed" && exit 1)
  echo "chem_data package downloaded."
fi

echo "Starting chem_data extraction/install."

if [ -n "$LOCAL_SCRATCH" ] && [ -d "$LOCAL_SCRATCH" ]; then
echo "Copying to LOCAL_SCRATCH..."
  cp $HOME/tmp/chem_data.conda $LOCAL_SCRATCH/chem_data.conda || (echo "Copy to LOCAL_SCRATCH failed" && exit 1)
  echo "Creating extract dir..."
  mkdir -p $LOCAL_SCRATCH/chem_data_extract
  echo "Starting unzip of conda package..."
  unzip $LOCAL_SCRATCH/chem_data.conda -d $LOCAL_SCRATCH/chem_data_extract || (echo "Unzip failed" && exit 1)
  echo "Listing extract contents for debug..."
  ls -R $LOCAL_SCRATCH/chem_data_extract > $LOCAL_SCRATCH/extract_contents.log
  echo "Starting zstd decompression of pkg.tar.zst..."
  zstd -d $LOCAL_SCRATCH/chem_data_extract/pkg-chem_data-2025.12-pyhe0d8492_0.tar.zst -o $LOCAL_SCRATCH/chem_data_extract/pkg.tar || (echo "zstd decompression failed" && exit 1)
  echo "Starting tar extraction of pkg.tar..."
  tar -xf $LOCAL_SCRATCH/chem_data_extract/pkg.tar -C $LOCAL_SCRATCH/chem_data_extract || (echo "Tar extraction failed" && exit 1)
  echo "Listing full extract contents after tar..."
  ls -R $LOCAL_SCRATCH/chem_data_extract > $LOCAL_SCRATCH/full_extract_contents.log
  echo "Copying from extract..."
  cp -r $LOCAL_SCRATCH/chem_data_extract/site-packages/chem_data $CONDA_PREFIX/lib/python3.12/site-packages/ || (echo "Copy from extract failed" && exit 1)
  rm -rf $LOCAL_SCRATCH/chem_data_extract  # Limpia
  echo "chem_data extracted from LOCAL_SCRATCH."
else
  echo "Using HOME/tmp for chem_data installation."
  conda install $HOME/tmp/chem_data.conda -y --verbose --debug || (echo "Conda install failed" && exit 1)
fi

echo "Finished chem_data extraction/install."
```

Esta parte del script merece cierto detenimiento, primeramente se ve un bloque de comprobación, esto se hace porque el .conda descargado es un fichero relativamente grande, en función del sistema en el que se instale y la conexión puede tardar minutos en descargarse, por tanto, si ya se ha descargado previamente no se vuelve a descargar. Una vez descargado se guarda en `$HOME/tmp`, por tanto si se quiere eliminar el .conda tras la instalación se puede hacer borrando ese fichero.

Tras descargar el fichero .conda se procede a su instalación. En este caso se comprueba si existe la variable de entorno `LOCAL_SCRATCH`. Esto se debe a que algunos clusters de computación trabajan sobre sistemas de ficheros como beegfs que trabajan muy mal sobre fichero pequeños, en algunos casos llegando a romper por completo el fichero, los .conda son ficheros comprimidos que contienen muchos fichero pequeños, por tanto, no es lo mejor trabajar sobre este tipo de sistemas de ficheros. Para solventar este problema los clusters suelen disponer de una variable de entorno llamada `LOCAL_SCRATCH` que apunta a un sistema de ficheros local (normalmente temporal) que no tiene estos problemas. Por tanto, si existe esta variable de entorno se usa para descomprimir e instalar el .conda, en caso contrario se instala de forma normal con `conda install`.

Además llama la atención la diferencia entre la instalación sin `LOCAL_SCRATCH` (un simple comando) y con `LOCAL_SCRATCH`. Esto se debe a que cuando se usa `LOCAL_SCRATCH` no se puede usar `conda install` directamente, pues este comando trabaja sobre el sistema de ficheros donde está instalado conda, por tanto, hay que descomprimir el .conda manualmente y copiar los ficheros necesarios a la carpeta de `site-packages` de conda. Esto requiere varios comandos `zstd` y `tar` para descomprimir el .conda y finalmente copiar los ficheros necesarios, se hacen gran cantidad de `echo` por el medio para facilitar la depuración en caso de fallo.

## 3.3. Instalación de APBS

El último software externo que no se puede instalar con `pip` es APB, por tanto se instala con la siguiente secuencia de comandos:

```bash
echo "Starting APBS download/check."

if [ ! -e $HOME/tmp/APBS-1.5-linux64.tar.gz ]; then
  wget https://github.com/Electrostatics/apbs/releases/download/v1.5.0/APBS-1.5-linux64.tar.gz -O $HOME/tmp/APBS-1.5-linux64.tar.gz
  mkdir -p $HOME/modern_masif/external_software/APBS
  echo "APBS package downloaded."
fi

tar -xzf $HOME/tmp/APBS-1.5-linux64.tar.gz -C $HOME/modern_masif/external_software/APBS --strip-components=1 || (echo "Tar APBS failed" && exit 1)
echo "Finished APBS extraction."
```

Se puede ver que la comprobación de si ya se ha descargado el fichero `.tar.gz` se hace de forma similar a la de chem_data, para evitar descargarlo varias veces. Tras descargarlo se descomprime en la carpeta `external_software/APBS` del repositorio.

## 4. Creación de las variables de entorno

MaSIF y algunas de las herramientas que se utilizan necesitan ciertas variables de entorno definidas. Para ello se utilizan los ficheros de actiavación y desactivación de conda (`deactivate.d` y `activate.d` respectivamente), de esta forma cada vez que se active el entorno `modern_masif` las variables se definirán automáticamente y al desactivar el entorno se eliminarán. No se pueden ahcer `export` directamente en el script de instalación porque estos cambios no afectarían a la terminal actual, solo al proceso del script de instalación.

```bash
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d
cat << 'EOF' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
export MODERN_MASIF_HOME="$HOME/modern_masif"
export CLIBD_MON="$CONDA_PREFIX/lib/python3.12/site-packages/chem_data/mon_lib"
export MSMS_BIN="$MODERN_MASIF_HOME/external_software/MSMS/msms.x86_64Linux2.2.6.1"
export PDB2PQR_BIN="$CONDA_PREFIX/bin/pdb2pqr"
export APBS_BIN="$MODERN_MASIF_HOME/external_software/APBS/bin/apbs"
export MULTIVALUE_BIN="$MODERN_MASIF_HOME/external_software/APBS/share/apbs/tools/bin/multivalue"
export OLD_LD_LIBRARY_PATH=$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$MODERN_MASIF_HOME/external_software/libs:$MODERN_MASIF_HOME/external_software/APBS/lib:$LD_LIBRARY_PATH
EOF
cat << 'EOF' > $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh
unset MODERN_MASIF_HOME
unset CLIBD_MON
unset MSMS_BIN
unset PDB2PQR_BIN
unset APBS_BIN
unset MULTIVALUE_BIN
export LD_LIBRARY_PATH=$OLD_LD_LIBRARY_PATH
unset OLD_LD_LIBRARY_PATH
EOF

echo "Environment variables set for modern_masif."
```

> ATENCIÓN: Muchas de las variables de entorno asumen que se ha instalado el repositorio en `/home` de no ser así modifica los valores que hacen referencia a esa ruta.

## 5. Instalación de librerías de Python

Tras todos los pasos anteriores se puede proceder a instalar las librerías de python necesarias que sí se pueden instalar mediante pip. Para ello se ejecuta el siguiente bloque de código:

```bash
conda deactivate
conda activate modern_masif

[ -e $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5 ]    || ln -s $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5.9    $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5
[ -e $MODERN_MASIF_HOME/external_software/libs/libreadline.so.6 ] || ln -s $MODERN_MASIF_HOME/external_software/libs/libreadline.so.7.0 $MODERN_MASIF_HOME/external_software/libs/libreadline.so.6

echo "Library symlinks created."

chmod +x -R $MODERN_MASIF_HOME
pip install -e $MODERN_MASIF_HOME

echo "Installation completed successfully."
```

Primeramente se desactiva y activa el entorno para asegurarse de que las variables de entorno están definidas correctamente. Tras esto se crean un par de enlaces simbólicos necesarios para algunas librerías compartidas que usa MSMS, esto es necesario porque las librerías compartidas tienen versiones diferentes en distintas distribuciones de Linux y puede que no coincidan exactamente con las que usa MSMS, por tanto, se crean estos enlaces simbólicos para evitar problemas.

También es muy importante el comando `chmod +x -R $MODERN_MASIF_HOME`, esto asegura que todos los scripts del repositorio tienen permisos de ejecución, en caso contrario puede que algunos scripts no se puedan ejecutar y den error, no es necesario ser root para ejecutar este comando.

Finalmente se hace un `pip install -e` del repositorio, esto instala todas las librerías de python necesarias que se encuentran en el fichero `pyproject.toml` del repositorio.