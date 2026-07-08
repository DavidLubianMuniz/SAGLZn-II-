import numpy as np
from scipy.stats import gmean

class VertexPooler:
    def __init__(self, pooling_method='mean', threshold=0.5):
        self.pooling_method = pooling_method
        self.threshold = threshold
        if pooling_method not in ['mean', 'max', 'min', 'gmean']:
            raise ValueError("Pooling method must be one of: 'mean', 'max', 'min', 'gmean'.")

    @classmethod
    def from_masif_files(cls, prefix='', pooling_method='mean', threshold=0.5):
        instance = cls(pooling_method, threshold)
        
        x_path = f"{prefix}_X.npy"
        X = np.load(x_path)
        vertex_count = X.shape[0]
        
        indices_path = f"{prefix}_list_indices.npy"
        patch_to_vertices = np.load(indices_path, allow_pickle=True)
        
        vertex_to_patches = [[] for _ in range(vertex_count)]
        for patch_idx, vertices_in_patch in enumerate(patch_to_vertices):
            for v in vertices_in_patch:
                if isinstance(v, (int, np.integer)):
                    vertex_to_patches[v].append(patch_idx)
        
        instance.vertex_to_patches = vertex_to_patches
        return instance

    def compute_vertex_scores(self, protein_prob, patch_probs):
        if not hasattr(self, 'vertex_to_patches'):
            raise ValueError("Carga los archivos MaSIF primero con from_masif_files.")
        
        vertex_to_patches = self.vertex_to_patches
        num_vertices = len(vertex_to_patches)
        soft_scores = np.zeros(num_vertices)
        
        for v in range(num_vertices):
            patch_indices = vertex_to_patches[v]
            if not patch_indices:
                soft_scores[v] = 0.0
                continue
            
            probs = patch_probs[patch_indices]
            
            if self.pooling_method == 'mean':
                soft_scores[v] = np.mean(probs)
            elif self.pooling_method == 'max':
                soft_scores[v] = np.max(probs)
            elif self.pooling_method == 'min':
                soft_scores[v] = np.min(probs)
            elif self.pooling_method == 'gmean':
                soft_scores[v] = gmean(probs) if np.all(probs > 0) else 0.0
        
        hard_scores = (soft_scores >= self.threshold).astype(int)
        
        return {
            'protein_prob': protein_prob,
            'soft_vertex_scores': soft_scores,
            'hard_vertex_scores': hard_scores
        }

    def generate_ply_with_scores(self, ply_path, output_ply_path, protein_prob, patch_probs):
        results = self.compute_vertex_scores(protein_prob, patch_probs)
        soft_scores = results['soft_vertex_scores']
        hard_scores = results['hard_vertex_scores']
        
        with open(ply_path, 'r') as f:
            lines = f.readlines()
        
        header_end = lines.index('end_header\n') + 1
        header = lines[:header_end]
        
        num_vertices = None
        property_lines = []
        for line in header:
            if line.startswith('element vertex'):
                num_vertices = int(line.split()[2])
            elif line.startswith('property') and 'vertex' in header[header.index(line) - 1]:  # Solo propiedades de vértices
                property_lines.append(line)
        
        if num_vertices != len(soft_scores):
            raise ValueError(f"El número de vértices en .ply ({num_vertices}) no coincide con los scores ({len(soft_scores)}).")
        
        new_properties = [
            'property float soft_score\n',
            'property int hard_score\n'
        ]
        header = header[:-1] + new_properties + ['end_header\n']  # Reemplaza el end_header

        vertex_lines = []
        face_start = None
        for i in range(header_end, len(lines)):
            if lines[i].startswith('element face') or face_start:
                face_start = i
                break
            vertex_lines.append(lines[i].strip())
        
        if len(vertex_lines) != num_vertices:
            raise ValueError("Not all vertex lines were read correctly from the .ply file.")
        
        new_vertex_lines = []
        for v_idx, v_line in enumerate(vertex_lines):
            new_vertex_lines.append(f"{v_line} {soft_scores[v_idx]:.6f} {hard_scores[v_idx]}\n")
        
        face_lines = lines[face_start:] if face_start else []
        
        with open(output_ply_path, 'w') as f:
            f.writelines(header)
            f.writelines(new_vertex_lines)
            f.writelines(face_lines)
        
        print(f"New .ply file with scores saved to: {output_ply_path}")