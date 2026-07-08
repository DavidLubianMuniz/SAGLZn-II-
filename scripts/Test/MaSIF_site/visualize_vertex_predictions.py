import argparse
import os

import numpy as np


def resolve_vertex_npz_path(args) -> str:
    if args.vertex_npz is not None:
        return args.vertex_npz

    if args.results_dir is None or args.protein_id is None:
        raise ValueError('Use --vertex_npz or (--results_dir and --protein_id).')

    return os.path.join(args.results_dir, 'per_protein_vertex', f'{args.protein_id}.npz')


def load_vertex_payload(npz_path: str) -> dict:
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f'Vertex prediction file not found: {npz_path}')

    payload = np.load(npz_path, allow_pickle=True)
    protein_id = None
    if 'protein_id' in payload.files and payload['protein_id'].size > 0:
        protein_id = str(payload['protein_id'].reshape(-1)[0])

    threshold = 0.5
    if 'threshold' in payload.files and payload['threshold'].size > 0:
        threshold = float(payload['threshold'].reshape(-1)[0])

    pooling_method = None
    if 'pooling_method' in payload.files and payload['pooling_method'].size > 0:
        pooling_method = str(payload['pooling_method'].reshape(-1)[0])

    coords = None
    if 'vertex_coords' in payload.files:
        coords_arr = payload['vertex_coords']
        if coords_arr.ndim == 2 and coords_arr.shape[1] == 3 and coords_arr.shape[0] > 0:
            coords = coords_arr

    probs = payload['vertex_probs'].astype(np.float32).reshape(-1)
    labels = payload['vertex_labels'].astype(np.int64).reshape(-1)

    if probs.shape[0] != labels.shape[0]:
        raise ValueError(
            f'Mismatched shapes in {npz_path}: probs={probs.shape[0]}, labels={labels.shape[0]}'
        )

    abs_error = np.abs(probs - labels.astype(np.float32))

    return {
        'protein_id': protein_id,
        'threshold': threshold,
        'pooling_method': pooling_method,
        'coords': coords,
        'probs': probs,
        'labels': labels,
        'abs_error': abs_error,
    }


def resolve_mesh_path(
    root_dir: str | None,
    results_dir: str | None,
    protein_id: str | None,
    mesh_ply: str | None,
):
    if mesh_ply is not None:
        if os.path.isfile(mesh_ply):
            return mesh_ply
        raise FileNotFoundError(f'Mesh file not found: {mesh_ply}')

    if protein_id is None:
        return None

    if results_dir is not None:
        mesh_from_results = os.path.join(results_dir, 'per_protein_vertex_ply', f'{protein_id}.ply')
        if os.path.isfile(mesh_from_results):
            return mesh_from_results

    if root_dir is not None:
        mesh_from_root = os.path.join(root_dir, protein_id, 'pdb_triangulation_extract', f'{protein_id}.ply')
        if os.path.isfile(mesh_from_root):
            return mesh_from_root

    return None


def adaptive_clim(values, lower_percentile: float = 1.0, upper_percentile: float = 99.0) -> list[float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return [0.0, 1.0]

    lo = float(np.percentile(arr, lower_percentile))
    hi = float(np.percentile(arr, upper_percentile))

    if not np.isfinite(lo) or not np.isfinite(hi):
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))

    if hi <= lo:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))

    if hi <= lo:
        eps = 1e-3
        lo -= eps
        hi += eps

    return [lo, hi]


def minmax_normalize(values, eps: float = 1e-12):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = np.where(np.isfinite(arr), arr, 0.0)

    if arr.size == 0:
        return arr.astype(np.float32), 0.0, 0.0, 0.0

    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = vmax - vmin

    if span < eps:
        # Degenerate case: all values are virtually equal, so strict min-max is undefined.
        # Keep a neutral value to avoid introducing artificial structure.
        return np.full_like(arr, 0.5, dtype=np.float32), vmin, vmax, span

    normalized = (arr - vmin) / span
    normalized = np.clip(normalized, 0.0, 1.0)
    return normalized.astype(np.float32), vmin, vmax, span


def build_polydata_from_payload(payload: dict):
    try:
        import pyvista as pv
    except Exception as e:
        raise RuntimeError('pyvista is required for visualization.') from e

    mesh = None

    if payload.get('mesh_path') is not None:
        mesh = pv.read(payload['mesh_path'])
        if int(mesh.n_points) != int(payload['probs'].shape[0]):
            print(
                '[VIS] Mesh vertex count does not match predictions. Falling back to point cloud.'
            )
            mesh = None

    if mesh is None:
        coords = payload.get('coords')
        if coords is None:
            raise RuntimeError(
                'No mesh available and vertex coordinates were not stored in the .npz file.'
            )
        mesh = pv.PolyData(coords)

    mesh.point_data['gt_iface'] = payload['labels'].astype(np.float32)
    mesh.point_data['pred_prob'] = payload['probs'].astype(np.float32)
    mesh.point_data['abs_error'] = payload['abs_error'].astype(np.float32)
    mesh.point_data['pred_iface_default'] = (
        payload['probs'] >= float(payload['threshold'])
    ).astype(np.float32)
    return mesh


def show_visualization(payload: dict) -> None:
    try:
        import pyvista as pv
    except Exception as e:
        raise RuntimeError('pyvista is required for visualization.') from e

    mesh = build_polydata_from_payload(payload)

    probs = payload['probs'].astype(np.float64)
    abs_error = payload['abs_error'].astype(np.float64)
    probs_minmax, raw_min, raw_max, raw_span = minmax_normalize(probs)
    abs_error_minmax = np.abs(probs_minmax.astype(np.float64) - payload['labels'].astype(np.float64))

    mesh.point_data['pred_prob_minmax'] = probs_minmax
    mesh.point_data['abs_error_minmax'] = abs_error_minmax.astype(np.float32)

    threshold = float(payload.get('threshold', 0.5))

    pred_min = float(np.nanmin(probs)) if probs.size > 0 else float('nan')
    pred_max = float(np.nanmax(probs)) if probs.size > 0 else float('nan')
    pred_mean = float(np.nanmean(probs)) if probs.size > 0 else float('nan')
    pred_std = float(np.nanstd(probs)) if probs.size > 0 else float('nan')
    pred_pos_ratio = float(np.mean(probs >= threshold)) if probs.size > 0 else 0.0

    pred_clim = adaptive_clim(probs, lower_percentile=1.0, upper_percentile=99.0)
    err_clim = adaptive_clim(abs_error, lower_percentile=1.0, upper_percentile=99.0)

    print(
        f'[VIS] pred_prob stats: min={pred_min:.6f}, max={pred_max:.6f}, '
        f'mean={pred_mean:.6f}, std={pred_std:.6f}, frac>=thr={pred_pos_ratio:.3f}'
    )
    print(f'[VIS] adaptive clim: pred_prob={pred_clim}, abs_error={err_clim}')
    print(
        f'[VIS] minmax stats: raw_min={raw_min:.6f}, raw_max={raw_max:.6f}, '
        f'raw_span={raw_span:.6e}, minmax_min={float(np.min(probs_minmax)):.3f}, '
        f'minmax_max={float(np.max(probs_minmax)):.3f}'
    )

    if pred_pos_ratio <= 0.001 or pred_pos_ratio >= 0.999:
        print(
            '[VIS][WARN] Binary prediction at the default threshold is almost constant '
            '(all or nearly all vertices in the same class).'
        )
    if (pred_max - pred_min) < 1e-3:
        print(
            '[VIS][WARN] Predicted probabilities have very low dynamic range. '
            'The model output is close to constant for this protein.'
        )
    if raw_span < 1e-12:
        print(
            '[VIS][WARN] Strict min-max normalization is degenerate because raw range is ~0. '
            'Using a neutral constant value (0.5) for minmax visualization.'
        )

    plotter = pv.Plotter(shape=(1, 5), window_size=(2800, 650))

    plotter.subplot(0, 0)
    plotter.add_text('Ground truth (iface)', font_size=12)
    plotter.add_mesh(mesh.copy(), scalars='gt_iface', cmap='coolwarm', clim=[0.0, 1.0], show_scalar_bar=True)

    plotter.subplot(0, 1)
    plotter.add_text(
        (
            'Predicted probability (local contrast)\n'
            f'min={pred_min:.4f}, max={pred_max:.4f}, std={pred_std:.4g}'
        ),
        font_size=11,
    )
    plotter.add_mesh(mesh.copy(), scalars='pred_prob', cmap='viridis', clim=pred_clim, show_scalar_bar=True)

    plotter.subplot(0, 2)
    plotter.add_text('Absolute error |p - y| (local contrast)', font_size=12)
    plotter.add_mesh(mesh.copy(), scalars='abs_error', cmap='magma', clim=err_clim, show_scalar_bar=True)

    plotter.subplot(0, 3)
    plotter.add_text('Predicted probability (min-max 0..1)', font_size=12)
    plotter.add_mesh(mesh.copy(), scalars='pred_prob_minmax', cmap='viridis', clim=[0.0, 1.0], show_scalar_bar=True)

    plotter.subplot(0, 4)
    plotter.add_text('Absolute error |p_minmax - y|', font_size=12)
    plotter.add_mesh(mesh.copy(), scalars='abs_error_minmax', cmap='magma', clim=[0.0, 1.0], show_scalar_bar=True)

    title = payload.get('protein_id') or 'unknown_protein'
    pooling_method = payload.get('pooling_method') or 'mean'
    plotter.add_title(
        (
            f'Protein: {title} | pooling={pooling_method} | threshold={threshold:.3f} '
            f'| frac(pred>=thr)={pred_pos_ratio:.3f}'
        )
    )

    plotter.link_views()
    plotter.show()


def _init_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--vertex_npz',
        type=str,
        default=None,
        help='Path to a per-protein .npz generated by base_site_test.py.'
    )

    parser.add_argument(
        '--results_dir',
        type=str,
        default=None,
        help='Checkpoint output directory that contains per_protein_vertex/.'
    )

    parser.add_argument(
        '--protein_id',
        type=str,
        default=None,
        help='Protein ID to visualize when using --results_dir.'
    )

    parser.add_argument(
        '--root_dir',
        type=str,
        default=None,
        help='Root data directory to load the original .ply mesh when available.'
    )

    parser.add_argument(
        '--mesh_ply',
        type=str,
        default=None,
        help='Optional explicit mesh .ply path. If provided, it has highest priority.'
    )

    return parser


if __name__ == '__main__':
    parser = _init_parser()
    args = parser.parse_args()

    npz_path = resolve_vertex_npz_path(args)
    payload = load_vertex_payload(npz_path)

    if payload.get('protein_id') is None:
        payload['protein_id'] = args.protein_id

    payload['mesh_path'] = resolve_mesh_path(
        root_dir=args.root_dir,
        results_dir=args.results_dir,
        protein_id=payload.get('protein_id'),
        mesh_ply=args.mesh_ply,
    )

    show_visualization(payload)
