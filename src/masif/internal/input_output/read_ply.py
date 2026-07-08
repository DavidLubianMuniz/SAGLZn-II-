from fileinput import filename
import pymeshlab as pml
import numpy
"""
read_ply.py: Read a ply file from disk using pymesh and load the attributes used by MaSIF. 
Pablo Gainza - LPDI STI EPFL 2019
Released under an Apache License 2.0
"""

def read_ply(filename):
    # Read a ply file from disk using pymesh and load the attributes used by MaSIF. 
    # filename: the input ply file. 
    # returns data as tuple.
    ms = pml.MeshSet()
    ms.load_new_mesh(filename)
    mesh = ms.current_mesh()

    try:
        normals = mesh.vertex_normal_matrix
    except:
        normals = None

    try:
        charge = mesh.vertex_custom_scalar_attribute_array("vertex_charge")[:, 0]
    except:
        charge = numpy.array([0.0] * len(mesh.vertex_matrix))

    try:
        vertex_cb = mesh.vertex_custom_scalar_attribute_array("vertex_cb")[:, 0]
    except:
        vertex_cb = numpy.array([0.0] * len(mesh.vertex_matrix))

    try:
        vertex_hbond = mesh.vertex_custom_scalar_attribute_array("vertex_hbond")[:, 0]
    except:
        vertex_hbond = numpy.array([0.0] * len(mesh.vertex_matrix))

    try:
        vertex_hphob = mesh.vertex_custom_scalar_attribute_array("vertex_hphob")[:, 0]
    except:
        vertex_hphob = numpy.array([0.0] * len(mesh.vertex_matrix))

    return (
        mesh.vertex_matrix,
        mesh.face_matrix,
        normals,
        charge,
        vertex_cb,
        vertex_hbond,
        vertex_hphob,
    )

