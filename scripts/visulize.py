import pyvista as pv
import numpy as np
import os

def load_protein(resolution, pdb_id):
    ply_path = os.path.join('data/data_preparation', resolution, pdb_id, 'pdb_triangulation_extract', f'{pdb_id}.ply')
    mesh = pv.read(ply_path)
    
    feats_dir = os.path.join('data/data_preparation', resolution, pdb_id, 'precompute')
    feats_path = os.path.join(feats_dir, f'_input_feat.npy')
    num_features = 0
    feature_names = ['Shape index', 'Distance-dependent curvature', 'Hidropathy', 'Continuum electrostatics', 'Free electrons / protons']
    if os.path.exists(feats_path):
        feats = np.load(feats_path)
        num_features = feats.shape[1] if len(feats.shape) > 1 else 1
        for i in range(num_features):
            mesh.point_data[f'feat_{i}'] = feats[:, i] if num_features > 1 else feats
    else:
        print(f"No _input_feat.npy found in {feats_dir}, using default zeros.")
        mesh.point_data['default'] = np.zeros(mesh.n_points)
    
    iface_path = os.path.join(feats_dir, '_iface.npy')
    if os.path.exists(iface_path):
        iface = np.load(iface_path).flatten()
        mesh.point_data['iface'] = iface
        has_iface = True
    else:
        has_iface = False
    
    return mesh, num_features, feature_names, has_iface

data_dir = 'data/data_preparation'
sets = {}
for set in os.listdir(data_dir):
    set_path = os.path.join(data_dir, set)
    if os.path.isdir(set_path):
        proteins = []
        for prot in os.listdir(set_path):
            precompute_path = os.path.join(set_path, prot, 'precompute')
            if os.path.isdir(precompute_path) and any(f.endswith('_input_feat.npy') for f in os.listdir(precompute_path)):
                proteins.append(prot)
        if proteins:
            sets[set] = proteins

if not sets:
    print("Data not found", data_dir)
    exit()

# Select protein
print("Preprocessing sets found:", list(sets.keys()))
selected = input("Select one (e.g., r12.0_s200_mr1.7): ") or list(sets.keys())[0]
proteins = sets[selected]
print("Proteins found in ", selected, ":", proteins)
pdb_id = input("Select one (e.g., 1MBN_A): ") or proteins[0]

# Load
mesh, num_features, feature_names, has_iface = load_protein(selected, pdb_id)

# Interactive plotter
plotter = pv.Plotter()
active_scalar = 'feat_4' if num_features > 4 else 'feat_0' if num_features > 0 else 'default'
plotter.add_mesh(mesh, scalars=active_scalar, cmap='coolwarm')
plotter.add_text(f"Protein: {pdb_id}", position='upper_left', font_size=18, color='black')

plotter.add_scalar_bar(title=active_scalar, n_labels=5, position_x=0.25, position_y=0.01, width=0.5, height=0.05, label_font_size=10, vertical=False)

# Callbacks for buttons (one per feature)
def create_toggle(i):
    def callback(state):
        if state:
            mesh.set_active_scalars(f'feat_{i}')
            plotter.scalar_bar.SetTitle(f'feat_{i}')
            plotter.update()
    return callback

# Add stacked buttons
button_height = 30
start_y = 10
for i in range(num_features):
    label_pos = (40, start_y + i * button_height)  # A la derecha del botón
    plotter.add_text(feature_names[i % len(feature_names)], position=label_pos, font_size=12, color='black')
    
    plotter.add_checkbox_button_widget(
        create_toggle(i),
        value=(i == 4 if num_features > 4 else i == 0),
        position=(10, start_y + i * button_height),
        size=25,
        color_on='blue'
    )

# Botón extra para iface si existe (e.g., para heatmaps NAF)
if has_iface:
    def toggle_iface(state):
        if state:
            mesh.set_active_scalars('iface')
            plotter.scalar_bar.SetTitle('Interfaz')
            plotter.update()
    plotter.add_checkbox_button_widget(
        toggle_iface,
        value=False,
        position=(10, start_y + num_features * button_height),
        size=25,
        color_on='green'
    )
    plotter.add_text('Interfaz (iface)', position=(40, start_y + num_features * button_height), font_size=12, color='black')

plotter.show()