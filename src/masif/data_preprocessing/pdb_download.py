#!/usr/bin/python
import Bio
from Bio.PDB import * 
import sys
import importlib
import os, shutil

from masif.internal.input_output.protonate import protonate

def download(protein, save_dir, tmp_dir):
    download_save_dir = os.path.join(save_dir, "pdb_download_protonate")

    if not os.path.exists(download_save_dir):
        os.makedirs(download_save_dir)

    if not os.path.exists(tmp_dir):
        os.mkdir(tmp_dir)

    in_fields = protein.split('_')
    pdb_id = in_fields[0]

    try:
        # Download pdb 
        pdbl = PDBList(server='https://files.wwpdb.org')
        pdb_filename = pdbl.retrieve_pdb_file(pdb_id, pdir=tmp_dir,file_format='pdb')
        # Copy raw pdb to output dir
        raw_pdb_filename = os.path.join(download_save_dir, pdb_id + "_raw.pdb")
        shutil.copy2(pdb_filename, raw_pdb_filename)

        ##### Protonate with reduce, if hydrogens included.
        # - Always protonate as this is useful for charges. If necessary ignore hydrogens later.
        protonated_file = os.path.join(download_save_dir, pdb_id + ".pdb")
        protonate(pdb_filename, protonated_file)
        pdb_filename = protonated_file
        print("Download PDB + protonate done. Protonated PDB saved to", protonated_file)
    except Exception as e:
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        raise e

    

