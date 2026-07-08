#!/bin/bash

if [ -d "$HOME/miniconda3" ]; then
  echo "Miniconda already installed in $HOME/miniconda3."
else
  echo "Installing Miniconda..."
  cd ~

  if [ ! -e $HOME/tmp/miniconda.sh ]; then
    mkdir -p $HOME/tmp
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh || (echo "Wget Miniconda failed" && exit 1)
    echo "Miniconda package downloaded."
  fi

  bash miniconda.sh -b -p $HOME/miniconda3
  source $HOME/miniconda3/etc/profile.d/conda.sh
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
  echo "Miniconda installed."
fi

source $HOME/miniconda3/etc/profile.d/conda.sh

cd $HOME/modern_masif

if conda env list | grep -q "modern_masif"; then
  echo "Env modern_masif already exists."
else
  conda create -n modern_masif python=3.12 -y
fi

conda activate modern_masif

conda install -c conda-forge pdb2pqr=3.6.1 pymeshlab=2025.7 biopython libglu libopengl zstd lightning -y || (echo "Basic packages install failed" && exit 1)
conda install anaconda::mpfr -y || (echo "mpfr install failed" && exit 1)

echo "Basic conda packages installed."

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
echo "Starting APBS download/check."

if [ ! -e $HOME/tmp/APBS-1.5-linux64.tar.gz ]; then
  wget https://github.com/Electrostatics/apbs/releases/download/v1.5.0/APBS-1.5-linux64.tar.gz -O $HOME/tmp/APBS-1.5-linux64.tar.gz
  mkdir -p $HOME/modern_masif/external_software/APBS
  echo "APBS package downloaded."
fi

mkdir -p $HOME/modern_masif/external_software/APBS
tar -xzf $HOME/tmp/APBS-1.5-linux64.tar.gz -C $HOME/modern_masif/external_software/APBS --strip-components=1 || (echo "Tar APBS failed" && exit 1)
echo "Finished APBS extraction."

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

conda deactivate
conda activate modern_masif

[ -e $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5 ]    || ln -s $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5.9    $MODERN_MASIF_HOME/external_software/libs/libtinfo.so.5
[ -e $MODERN_MASIF_HOME/external_software/libs/libreadline.so.6 ] || ln -s $MODERN_MASIF_HOME/external_software/libs/libreadline.so.7.0 $MODERN_MASIF_HOME/external_software/libs/libreadline.so.6

echo "Library symlinks created."

chmod +x -R $MODERN_MASIF_HOME
pip install -e $MODERN_MASIF_HOME

echo "Installation completed successfully."
