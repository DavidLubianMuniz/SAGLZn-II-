"""
protonate.py: Wrapper method for the reduce program: protonate (i.e., add hydrogens) a pdb using reduce 
                and save to an output file.
Pablo Gainza - LPDI STI EPFL 2019
Released under an Apache License 2.0
"""

from subprocess import Popen, PIPE, run
from IPython.core.debugger import set_trace
import os, shutil, tempfile, glob


def protonate(in_pdb_file, out_pdb_file):
    # protonate (i.e., add hydrogens) a pdb using reduce and save to an output file.
    # in_pdb_file: file to protonate.
    # out_pdb_file: output file where to save the protonated pdb file. 

    reduce2 = shutil.which("mmtbx.reduce2")
    if not reduce2:
        raise RuntimeError("mmtbx.reduce2 not found in PATH. Activate your cctbx/phenix env.")

    out_pdb = os.path.abspath(out_pdb_file)
    os.makedirs(os.path.dirname(out_pdb) or ".", exist_ok=True)

    # reduce2 writes output file(s) to disk; stdout is mainly the log.
    cmd = [reduce2, "output.target_output_format=pdb", f"output.filename={out_pdb_file}", "overwrite=True", in_pdb_file]
    res = run(cmd, stdout=PIPE, stderr=PIPE, text=True)

    if res.returncode != 0:
        raise RuntimeError(
            "reduce2 failed\n"
            f"STDOUT:\n{res.stdout}\n"
            f"STDERR:\n{res.stderr}\n"
        )

    return out_pdb