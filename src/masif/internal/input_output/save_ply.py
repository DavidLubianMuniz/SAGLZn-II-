import pymeshlab as pml
import numpy as np
"""
read_ply.py: Save a ply file to disk using pymesh and load the attributes used by MaSIF. 
Pablo Gainza - LPDI STI EPFL 2019
Released under an Apache License 2.0
"""

def form_mesh(vertices, faces): 
    V = np.asarray(vertices, dtype=np.float64) 
    F = np.asarray(faces, dtype=np.int32) 
    return pml.Mesh(vertex_matrix=V, face_matrix=F) 
    
def save_ply(
    filename,
    vertices,
    faces=[],
    normals=None,
    charges=None,
    vertex_cb=None,
    hbond=None,
    hphob=None,
    iface=None,
    zn_labels=None,
    zn_lewis_donor=None,
    extra_vertex_props=None,
    normalize_charges=False,
): 
    """ Save vertices, mesh in ply format. vertices: coordinates of vertices faces: mesh """ 
    V = np.asarray(vertices, dtype=np.float64) 
    F = np.asarray(faces, dtype=np.int32) if len(faces) else np.zeros((0, 3), dtype=np.int32) 
    n = V.shape[0] 
    m = F.shape[0] 
    
    mesh = form_mesh(vertices, faces) 
    props = {} 
    
    if charges is not None: 
        c = np.asarray(charges, dtype=np.float32) 
        if normalize_charges: 
            c = c / 10.0 
        props["charge"] = c 
            
    if hbond is not None: 
        hb = np.asarray(hbond, dtype=np.float64).reshape(-1) 
        if hb.shape[0] != n: 
            raise ValueError(f"hbond must be length N. Got {hb.shape[0]} expected {n}") 
        props["hbond"] = hb 
    
    if hphob is not None: 
        hp = np.asarray(hphob, dtype=np.float64).reshape(-1) 
        if hp.shape[0] != n: 
            raise ValueError(f"hphob must be length N. Got {hp.shape[0]} expected {n}") 
        props["hphob"] = hp 
            
    if iface is not None: 
        ic = np.asarray(iface, dtype=np.float64).reshape(-1) 
        if ic.shape[0] != n: 
            raise ValueError(f"iface must be length N. Got {ic.shape[0]} expected {n}") 
        props["iface"] = ic 
    
    if zn_labels is not None: 
        zl = np.asarray(zn_labels, dtype=np.float64).reshape(-1) 
        if zl.shape[0] != n: 
            raise ValueError(f"zn_labels must be length N. Got {zl.shape[0]} expected {n}") 
        props["zn_label"] = zl

    if zn_lewis_donor is not None:
        zld = np.asarray(zn_lewis_donor, dtype=np.float64).reshape(-1)
        if zld.shape[0] != n:
            raise ValueError(f"zn_lewis_donor must be length N. Got {zld.shape[0]} expected {n}")
        props["zn_lewis_donor"] = zld

    if extra_vertex_props is not None:
        for pname, values in extra_vertex_props.items():
            if pname in props or pname in {"x", "y", "z"}:
                raise ValueError(f"Duplicate or reserved PLY vertex property: {pname}")
            arr = np.asarray(values, dtype=np.float64).reshape(-1)
            if arr.shape[0] != n:
                raise ValueError(f"{pname} must be length N. Got {arr.shape[0]} expected {n}")
            if not np.isfinite(arr).all():
                raise ValueError(f"{pname} contains NaN/Inf")
            props[str(pname)] = arr

    if normals is not None: 
        N = np.asarray(normals, dtype=np.float32) 
        if N.shape != (mesh.vertex_number(), 3): 
            raise ValueError(f"normals: expected (N,3), got {N.shape}") 
        props["nx"] = N[:, 0] 
        props["ny"] = N[:, 1] 
        props["nz"] = N[:, 2] 
        
    if vertex_cb is not None: 
        cb = np.asarray(vertex_cb, dtype=np.float64).reshape(-1) 
        if cb.shape[0] != n: 
            raise ValueError(f"vertex_cb must be length N. Got {cb.shape[0]} expected {n}") 
        props["vertex_cb"] = cb 
        
    prop_names = list(props.keys()) 
    
    with open(filename, "w") as f: 
        f.write("ply\n") 
        f.write("format ascii 1.0\n") 
        f.write(f"element vertex {n}\n") 
        f.write("property float x\n") 
        f.write("property float y\n") 
        f.write("property float z\n") 
        
        for pname in prop_names: f.write(f"property float {pname}\n") 
        f.write(f"element face {m}\n") 
        f.write("property list uchar int vertex_indices\n") 
        f.write("end_header\n") 
        # vertices 
        for i in range(n): 
            row = [V[i, 0], V[i, 1], V[i, 2]] 
            for pname in prop_names: 
                row.append(float(props[pname][i])) 
            f.write(" ".join(f"{val:.6f}" for val in row) + "\n") 
            
        #faces 
        for i in range(m): 
            a, b, c = F[i] 
            f.write(f"3 {int(a)} {int(b)} {int(c)}\n")
