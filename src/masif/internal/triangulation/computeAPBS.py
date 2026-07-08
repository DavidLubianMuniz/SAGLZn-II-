import os
import numpy as np
from subprocess import Popen, PIPE

from masif.config.global_vars import apbs_bin, pdb2pqr_bin, multivalue_bin
import random

"""
computeAPBS.py: Wrapper function to compute the Poisson Boltzmann electrostatics for a surface using APBS.
Pablo Gainza - LPDI STI EPFL 2019
This file is part of MaSIF.
Released under an Apache License 2.0
"""

def computeAPBS(vertices, pdb_file, tmp_file_base):
    """
        Calls APBS, pdb2pqr, and multivalue and returns the charges per vertex
    """
    fields = tmp_file_base.split("/")[0:-1]
    directory = "/".join(fields) + "/"
    filename_base = tmp_file_base.split("/")[-1]
    pdbname = pdb_file.split("/")[-1]

    args = [
        pdb2pqr_bin,
        "--ff", "PARSE",
        "--whitespace",
        "--noopt",
        "--apbs-input", filename_base+".in",
        pdbname,
        filename_base,
    ]
    p2 = Popen(args, stdout=PIPE, stderr=PIPE, cwd=directory)
    stdout, stderr = p2.communicate()

    if p2.returncode != 0:
        print("pdb2pqr failed")
        print(stderr)
        raise RuntimeError("pdb2pqr failed")

    args = [apbs_bin, filename_base + ".in"]
    p2 = Popen(args, stdout=PIPE, stderr=PIPE, cwd=directory)
    stdout, stderr = p2.communicate()

    if p2.returncode != 0:
        print("APBS failed")
        print(stderr)
        raise RuntimeError("APBS failed")

    vertfile = open(directory + "/" + filename_base + ".csv", "w")
    for vert in vertices:
        vertfile.write("{},{},{}\n".format(vert[0], vert[1], vert[2]))
    vertfile.close()

    args = [
        multivalue_bin,
        filename_base + ".csv",
        filename_base + ".dx",
        filename_base + "_out.csv",
    ]
    p2 = Popen(args, stdout=PIPE, stderr=PIPE, cwd=directory)
    stdout, stderr = p2.communicate()

    if p2.returncode != 0:
        print("MULTIVALUE failed")
        print(stderr)
        raise RuntimeError("MULTIVALUE failed")

    # Read the charge file
    charges = np.zeros(len(vertices), dtype=np.float32)
    with open(tmp_file_base + "_out.csv", "r") as f:
        for ix, line in enumerate(f):
            parts = line.strip().split(",")
            charges[ix] = float(parts[3])

    rm_candidates = [
        os.path.join(directory, filename_base),          
        os.path.join(directory, f"{filename_base}.in"),
        os.path.join(directory, f"{filename_base}.dx"),
        os.path.join(directory, f"{filename_base}.dx.gz"),
        os.path.join(directory, f"{filename_base}.csv"),
        os.path.join(directory, f"{filename_base}_out.csv"),
    ]
    for path in rm_candidates:
        if os.path.exists(path):
            os.remove(path)

    return charges
