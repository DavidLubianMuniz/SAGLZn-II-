import os
import re
import glob
import ast
import argparse
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import struct
from itertools import combinations
from scipy.interpolate import griddata
import plotly.graph_objects as go
from scipy.signal import savgol_filter

METRIC_PREFIXES = ('val_', 'train_', 'patch_', 'vertex_', 'protein_')
SURFACE_METRIC_PREFIXES = ('val_patch_', 'patch_', 'vertex_', 'val_vertex_', 'protein_', 'val_protein_')
PROTEIN_REPORT_METRICS = ('val_patch_auroc', 'val_patch_f1', 'val_patch_kappa')
QUALITY_METRIC_EXCLUDE_TOKENS = (
    'selected_threshold',
    'selected_pooling',
    '_n_',
    'n_proteins',
    'n_vertex',
    'num_',
    'count',
)

def decode_varint(buffer, pos):
    value = 0
    shift = 0
    while True:
        byte = buffer[pos]
        value |= (byte & 0x7F) << shift
        pos += 1
        shift += 7
        if not (byte & 0x80):
            return value, pos

def parse_message(buffer, pos=0):
    data = {}
    end = len(buffer)
    while pos < end:
        header, pos = decode_varint(buffer, pos)
        field_number = header >> 3
        wire_type = header & 0x7
        if wire_type == 0:
            value, pos = decode_varint(buffer, pos)
            if field_number in data:
                if not isinstance(data[field_number], list):
                    data[field_number] = [data[field_number]]
                data[field_number].append(value)
            else:
                data[field_number] = value
        elif wire_type == 2:
            len_val, pos = decode_varint(buffer, pos)
            value = buffer[pos:pos + len_val]
            pos += len_val
            if field_number in data:
                if not isinstance(data[field_number], list):
                    data[field_number] = [data[field_number]]
                data[field_number].append(value)
            else:
                data[field_number] = value
        elif wire_type == 5:
            value = struct.unpack('<i', buffer[pos:pos+4])[0]
            pos += 4
            if field_number in data:
                if not isinstance(data[field_number], list):
                    data[field_number] = [data[field_number]]
                data[field_number].append(value)
            else:
                data[field_number] = value
        elif wire_type == 1:
            value = struct.unpack('<q', buffer[pos:pos+8])[0]
            pos += 8
            if field_number in data:
                if not isinstance(data[field_number], list):
                    data[field_number] = [data[field_number]]
                data[field_number].append(value)
            else:
                data[field_number] = value
        else:
            print(f'Unknown wire_type {wire_type} at pos {pos}, skipping')
            if wire_type == 1: pos += 8
            elif wire_type == 5: pos += 4
            elif wire_type == 0: _, pos = decode_varint(buffer, pos)
            else: pos += decode_varint(buffer, pos)[0]
    return data

def parse_summary(summary_bytes):
    summaries = {}
    summary_data = parse_message(summary_bytes)
    if 1 in summary_data:
        values = summary_data[1] if isinstance(summary_data[1], list) else [summary_data[1]]
        for value_bytes in values:
            value_data = parse_message(value_bytes)
            tag = None
            simple_value = None
            if 1 in value_data:
                tag = value_data[1].decode('utf-8')
            if 2 in value_data:
                int_val = value_data[2]
                simple_value = struct.unpack('<f', struct.pack('<i', int_val))[0]
            if tag and simple_value is not None:
                summaries[tag] = simple_value
    return summaries

def parse_event_file(event_path, evolution=False):
    with open(event_path, 'rb') as f:
        buffer = f.read()

    pos = 0
    metrics_series = {} if evolution else {}
    last_metrics = {} if not evolution else None
    while pos < len(buffer):
        if pos + 8 > len(buffer): break
        length = int.from_bytes(buffer[pos:pos+8], 'little')
        pos += 8
        if pos + 4 > len(buffer): break
        pos += 4
        if pos + length > len(buffer): break
        data = buffer[pos:pos + length]
        pos += length
        if pos + 4 > len(buffer): break
        pos += 4

        event_data = parse_message(data)
        step = None
        summary = {}
        if 2 in event_data:
            step = event_data[2]
        if 5 in event_data:
            summary = parse_summary(event_data[5])
        if step is not None and summary:
            for tag, value in summary.items():
                if tag.startswith(METRIC_PREFIXES):
                    if tag.startswith(SURFACE_METRIC_PREFIXES) and tag not in PROTEIN_REPORT_METRICS:
                        continue
                    if evolution:
                        if tag not in metrics_series:
                            metrics_series[tag] = []
                        metrics_series[tag].append((step, value))
                    else:
                        last_metrics[tag] = value

    if evolution:
        return metrics_series
    return last_metrics

def parse_event_files(event_paths, evolution=False):
    if evolution:
        merged = {}
        for event_path in sorted(event_paths):
            metrics = parse_event_file(event_path, evolution=True)
            for metric, series in metrics.items():
                merged.setdefault(metric, []).extend(series)

        for metric, series in merged.items():
            epoch_values = {}
            for step, value in sorted(series, key=lambda x: x[0]):
                epoch_values[int(step)] = float(value)
            merged[metric] = sorted(epoch_values.items())
        return merged

    merged = {}
    for event_path in sorted(event_paths):
        merged.update(parse_event_file(event_path, evolution=False))
    return merged

def load_vertex_metrics_for_log_dir(log_dir):
    candidates = [
        os.path.join(log_dir, 'vertex_metrics.json'),
        os.path.join(os.path.dirname(log_dir), 'vertex_metrics.json'),
    ]

    vertex_path = next((p for p in candidates if os.path.isfile(p)), None)
    if vertex_path is None:
        return {}

    try:
        with open(vertex_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as exc:
        print(f'Could not read vertex metrics from {vertex_path}: {exc}')
        return {}

    metrics = {}
    selected_metrics = data.get('selected_metrics')
    if isinstance(selected_metrics, dict):
        for key, value in selected_metrics.items():
            metric_name = f'val_patch_{key}'
            if metric_name in PROTEIN_REPORT_METRICS and isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[metric_name] = float(value)

    return metrics

def try_parse_scalar(value_str):
    s = value_str.strip()
    if s == '':
        return ''
    if s.lower() in ('true', 'false'):
        return s.lower() == 'true'
    try:
        if s.startswith('0') and len(s) > 1 and not s.startswith('0.') and not s.startswith('0e') and not s.startswith('0E'):
            raise ValueError
        return int(s)
    except:
        pass
    try:
        return float(s)
    except:
        pass
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        try:
            return ast.literal_eval(s)
        except:
            return s[1:-1]
    return s

def parse_list_value(value_str: str):
    # Limpieza agresiva para manejar multilínea YAML con -
    s = value_str.strip()
    if not s or s == '[]':
        return []

    if '\n' in s or re.search(r'(^|\s)-\s*', s):
        items = []
        for line in s.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith('-'):
                items.append(try_parse_scalar(line[1:].strip()))
            else:
                items.append(try_parse_scalar(line))
        return items

    stripped = s.strip()
    if stripped.startswith('[') and stripped.endswith(']'):
        inner = stripped[1:-1].strip()
        if inner == '':
            return []
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return parsed
        except:
            parts = [p.strip() for p in inner.split(',')]
            return [try_parse_scalar(p) for p in parts]

    return try_parse_scalar(stripped)

def normalize_param_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return tuple(normalize_param_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(normalize_param_value(v) for v in value)
    return value

def stringify_param_value(value):
    value = normalize_param_value(value)
    if isinstance(value, tuple):
        return '[' + ', '.join(map(str, value)) + ']'
    return str(value)

def read_training_params(params_path):
    hypers = {}
    current_key = None
    current_value_lines = []

    with open(params_path, 'r') as f:
        for line in f:
            line = line.rstrip()
            if ':' in line and not line.strip().startswith('-'):
                if current_key:
                    value = '\n'.join(current_value_lines).strip()
                    hypers[current_key] = normalize_param_value(parse_list_value(value))
                key, value_start = line.split(':', 1)
                current_key = key.strip()
                current_value_lines = [value_start.strip()]
            elif line.strip().startswith('-'):
                current_value_lines.append(line.strip())
            else:
                if current_key:
                    current_value_lines.append(line.strip())

    if current_key:
        value = '\n'.join(current_value_lines).strip()
        hypers[current_key] = normalize_param_value(parse_list_value(value))

    return hypers

def collect_data(base_dir, evolution=False):
    data = []
    for root, dirs, files in os.walk(base_dir):
        if 'hparams.yaml' in files:
            params_path = os.path.join(root, 'hparams.yaml')
            hypers = read_training_params(params_path)
            event_files = [f for f in files if 'tfevents' in f]
            event_paths = [os.path.join(root, f) for f in event_files]
            vertex_metrics = load_vertex_metrics_for_log_dir(root)

            if event_paths or vertex_metrics:
                if evolution:
                    metrics = parse_event_files(event_paths, evolution=True)
                else:
                    metrics = parse_event_files(event_paths)

                combined = {**hypers, **vertex_metrics, **metrics}
                combined['dir'] = root
                combined['_hyperparameter_names'] = list(hypers.keys())
                data.append(combined)
    df = pd.DataFrame(data)
    return df

def get_available_metrics(df):
    return sorted([
        c for c in df.columns
        if c.startswith(METRIC_PREFIXES)
        and not c.endswith('_last')
        and (not c.startswith(SURFACE_METRIC_PREFIXES) or c in PROTEIN_REPORT_METRICS)
    ])

def parse_metric_weights(selection_metrics):
    if not selection_metrics:
        return {
            'val_auroc': 3.0,
            'val_f1': 2.5,
            'val_kappa': 2.0,
            'val_loss': 2.0,
            'val_recall': 1.0,
            'val_precision': 1.0,
            'val_accuracy': 1.0,
            'val_patch_auroc': 2.0,
            'val_patch_f1': 1.5,
            'val_patch_kappa': 1.5,
        }

    weights = {}
    for item in selection_metrics:
        if '=' in item:
            k, v = item.split('=', 1)
            weights[k.strip()] = float(v.strip())
        else:
            weights[item.strip()] = 1.0
    return weights

def metric_higher_is_better(metric_name):
    name = metric_name.lower()
    if 'loss' in name:
        return False
    if any(token in name for token in ['brier', 'nll', 'ece', 'rmse', 'mean_abs_error']):
        return False
    return True

def compute_composite_trial_score(df, metric_weights):
    df_score = df.copy()

    usable_metrics = [m for m in metric_weights if m in df_score.columns]
    if not usable_metrics:
        return pd.Series(np.zeros(len(df_score)), index=df_score.index)

    score = np.zeros(len(df_score), dtype=float)

    for metric in usable_metrics:
        col = pd.to_numeric(df_score[metric], errors='coerce')

        if col.notna().sum() == 0:
            continue

        vmin, vmax = col.min(), col.max()

        if pd.isna(vmin) or pd.isna(vmax):
            continue

        if np.isclose(vmin, vmax):
            norm = pd.Series(np.full(len(col), 0.5), index=col.index)
        else:
            norm = (col - vmin) / (vmax - vmin)
            if not metric_higher_is_better(metric):
                norm = 1.0 - norm

        score += metric_weights[metric] * norm.fillna(0.0).values

    return pd.Series(score, index=df_score.index)

def detect_interesting_hyperparameter_pairs(df, hypers, score_col='__composite_score__', max_pairs=10, min_unique=2, min_gain=0.15):
    candidates = []

    for i, h1 in enumerate(hypers):
        for h2 in hypers[i + 1:]:
            if h1 not in df.columns or h2 not in df.columns:
                continue

            s1 = df[h1].apply(normalize_param_value)
            s2 = df[h2].apply(normalize_param_value)

            if s1.nunique(dropna=True) < min_unique or s2.nunique(dropna=True) < min_unique:
                continue

            tmp = pd.DataFrame({
                h1: s1,
                h2: s2,
                score_col: pd.to_numeric(df[score_col], errors='coerce')
            }).dropna(subset=[score_col])

            if tmp.empty:
                continue

            g1 = tmp.groupby(h1, dropna=False)[score_col].mean()
            g2 = tmp.groupby(h2, dropna=False)[score_col].mean()
            g12 = tmp.groupby([h1, h2], dropna=False)[score_col].mean()

            if len(g1) < 2 or len(g2) < 2 or len(g12) < 2:
                continue

            var1 = float(np.var(g1.values))
            var2 = float(np.var(g2.values))
            var12 = float(np.var(g12.values))

            best_single = max(var1, var2)
            if best_single <= 1e-12:
                gain = np.inf if var12 > 1e-12 else 0.0
            else:
                gain = (var12 - best_single) / best_single

            if gain >= min_gain:
                candidates.append((h1, h2, gain, var12, var1, var2))

    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates[:max_pairs]

def smooth_series(values, alpha=0.3):
    return pd.Series(values).ewm(alpha=alpha).mean().values

def build_epoch_metric_map(row, metric_weights, smooth_alpha=0.3):
    epoch_map = {}

    for metric in metric_weights:
        if metric not in row or not isinstance(row[metric], list) or len(row[metric]) == 0:
            continue

        series = sorted(row[metric], key=lambda x: x[0])
        steps = np.array([s for s, _ in series], dtype=int)
        values = np.array([v for _, v in series], dtype=float)

        smoothed = smooth_series(values, alpha=smooth_alpha)

        for step, value in zip(steps, smoothed):
            if step not in epoch_map:
                epoch_map[step] = {}
            epoch_map[step][metric] = float(value)

    return epoch_map

def choose_best_epoch_for_row(row, metric_weights, min_epoch=3, smooth_alpha=0.3, maturity_tau=4.0):
    epoch_map = build_epoch_metric_map(row, metric_weights, smooth_alpha=smooth_alpha)
    if not epoch_map:
        return None

    candidate_epochs = sorted(epoch_map.keys())
    valid_epochs = [e for e in candidate_epochs if e >= min_epoch]
    if not valid_epochs:
        valid_epochs = candidate_epochs

    records = []
    for epoch in valid_epochs:
        rec = {'epoch': epoch}
        rec.update(epoch_map[epoch])
        records.append(rec)

    epoch_df = pd.DataFrame(records)
    if epoch_df.empty:
        return None

    available_metrics = [m for m in metric_weights if m in epoch_df.columns and epoch_df[m].notna().any()]
    if not available_metrics:
        return None

    score = np.zeros(len(epoch_df), dtype=float)

    for metric in available_metrics:
        vals = epoch_df[metric].astype(float).values
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)

        if np.isclose(vmin, vmax):
            norm = np.full_like(vals, 0.5, dtype=float)
        else:
            norm = (vals - vmin) / (vmax - vmin)
            if not metric_higher_is_better(metric):
                norm = 1.0 - norm

        score += metric_weights[metric] * norm

    maturity = 1.0 - np.exp(-(epoch_df['epoch'].values - min_epoch + 1) / maturity_tau)
    maturity = np.clip(maturity, 0.15, 1.0)

    coverage = epoch_df[available_metrics].notna().sum(axis=1).values / len(available_metrics)

    epoch_df['composite_score'] = score * maturity * coverage

    best_idx = epoch_df['composite_score'].idxmax()
    best_row = epoch_df.loc[best_idx].to_dict()
    return best_row

def resolve_checkpoint_for_epoch(run_dir, epoch):
    ckpt_candidates = glob.glob(os.path.join(run_dir, '**', '*.ckpt'), recursive=True)
    if not ckpt_candidates:
        return None

    epoch = int(epoch)

    pattern = re.compile(rf'epoch[=\-_]?{epoch}\b')
    for ckpt in ckpt_candidates:
        name = os.path.basename(ckpt)
        if pattern.search(name):
            return ckpt

    pattern2 = re.compile(r'epoch[=\-_]?(\d+)')
    best_match = None
    for ckpt in ckpt_candidates:
        name = os.path.basename(ckpt)
        m = pattern2.search(name)
        if m and int(m.group(1)) == epoch:
            best_match = ckpt
            break
    if best_match:
        return best_match

    for ckpt in ckpt_candidates:
        if os.path.basename(ckpt).lower() == 'best.ckpt':
            return ckpt

    for ckpt in ckpt_candidates:
        if os.path.basename(ckpt).lower() == 'last.ckpt':
            return ckpt

    return ckpt_candidates[0]

def materialize_best_epoch_summary(df, metric_weights, min_epoch=3, smooth_alpha=0.3):
    rows = []

    metric_cols = [c for c in df.columns if c.startswith(METRIC_PREFIXES)]

    for _, row in df.iterrows():
        row_dict = row.to_dict()
        best = choose_best_epoch_for_row(row, metric_weights, min_epoch=min_epoch, smooth_alpha=smooth_alpha)

        if best is None:
            row_dict['selected_epoch'] = np.nan
            row_dict['selected_score'] = np.nan
            row_dict['selected_checkpoint'] = None
            rows.append(row_dict)
            continue

        selected_epoch = int(best['epoch'])
        row_dict['selected_epoch'] = selected_epoch
        row_dict['selected_score'] = float(best['composite_score'])
        row_dict['selected_checkpoint'] = resolve_checkpoint_for_epoch(row_dict['dir'], selected_epoch)

        for metric in metric_cols:
            if isinstance(row_dict.get(metric), list):
                series = sorted(row_dict[metric], key=lambda x: x[0])
                epoch_to_value = {int(s): float(v) for s, v in series}
                row_dict[metric] = epoch_to_value.get(selected_epoch, np.nan)

        rows.append(row_dict)

    return pd.DataFrame(rows)

def rank_best_models(df_best, metric_weights, top_k=10):
    if df_best.empty:
        return df_best

    usable_metrics = [m for m in metric_weights if m in df_best.columns]
    if not usable_metrics:
        return df_best

    score = np.zeros(len(df_best), dtype=float)

    for metric in usable_metrics:
        col = pd.to_numeric(df_best[metric], errors='coerce')
        if col.isna().all():
            continue

        vmin, vmax = col.min(), col.max()
        if pd.isna(vmin) or pd.isna(vmax):
            continue

        if np.isclose(vmin, vmax):
            norm = pd.Series(np.full(len(col), 0.5), index=col.index)
        else:
            norm = (col - vmin) / (vmax - vmin)
            if not metric_higher_is_better(metric):
                norm = 1.0 - norm

        score += metric_weights[metric] * norm.fillna(0.0).values

    out = df_best.copy()
    out['global_rank_score'] = score

    sort_cols = ['global_rank_score']
    ascending = [False]
    if 'selected_score' in out.columns:
        sort_cols.append('selected_score')
        ascending.append(False)

    out = out.sort_values(sort_cols, ascending=ascending).head(top_k)
    return out

def print_best_models_report(df_ranked):
    if df_ranked.empty:
        print('No se pudo determinar ningún mejor modelo.')
        return

    print('\n=== BEST MODELS RANKING ===')
    for i, (_, row) in enumerate(df_ranked.iterrows(), start=1):
        print(f'[{i}] Run: {row.get("dir")}')
        print(f'    Selected epoch: {row.get("selected_epoch")}')
        print(f'    Selected checkpoint: {row.get("selected_checkpoint")}')
        print(f'    Global rank score: {row.get("global_rank_score"):.4f}')
        if 'selected_score' in row and pd.notna(row['selected_score']):
            print(f'    In-run composite score: {row["selected_score"]:.4f}')

        interesting = [
            c for c in [
                'val_auroc', 'val_f1', 'val_kappa', 'val_loss', 'val_recall', 'val_precision', 'val_accuracy',
                'val_patch_auroc', 'val_patch_f1', 'val_patch_kappa',
            ]
            if c in row
        ]
        metric_str = ', '.join([f'{m}={row[m]:.4f}' for m in interesting if pd.notna(row[m])])
        if metric_str:
            print(f'    Metrics: {metric_str}')
        print()

def is_numeric_like_series(series):
    converted = pd.to_numeric(series, errors='coerce')
    return converted.notna().all()

def prepare_axis_labels(series):
    normalized = series.apply(normalize_param_value)
    labels = normalized.apply(stringify_param_value)
    categories = list(dict.fromkeys(labels.tolist()))
    label_to_pos = {label: i for i, label in enumerate(categories)}
    positions = labels.map(label_to_pos)
    return positions, categories, labels

def is_missing_param_value(value):
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, (list, tuple)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False

def get_hyperparameter_names(df):
    hyper_names = []
    seen = set()

    if '_hyperparameter_names' in df.columns:
        for value in df['_hyperparameter_names']:
            if isinstance(value, (list, tuple, set)):
                candidates = value
            else:
                continue

            for name in candidates:
                if name in df.columns and name not in seen:
                    seen.add(name)
                    hyper_names.append(name)

    if hyper_names:
        return hyper_names

    excluded = {
        'dir',
        'selected_epoch',
        'selected_score',
        'selected_checkpoint',
        'global_rank_score',
        '__composite_score__',
    }
    for col in df.columns:
        if col in excluded or col.startswith('_') or col.startswith(METRIC_PREFIXES):
            continue
        if col not in seen:
            seen.add(col)
            hyper_names.append(col)

    return hyper_names

def detect_varying_hypers(df, min_unique=2):
    varying = []

    for hyper in get_hyperparameter_names(df):
        if hyper not in df.columns:
            continue

        values = []
        for raw_value in df[hyper].tolist():
            value = normalize_param_value(raw_value)
            if is_missing_param_value(value):
                continue
            values.append(stringify_param_value(value))

        n_unique = len(set(values))
        if n_unique >= min_unique:
            varying.append((hyper, n_unique))

    return varying

def default_related_hyperparameter_pairs():
    return [
        ('rho', 'theta'),
        ('rho', 'n_rotations'),
        ('theta', 'n_rotations'),
        ('rho', 'max_rho'),
        ('n_conv_layers', 'n_conv_filters'),
        ('n_conv_layers', 'conv_kernel_size'),
        ('n_conv_filters', 'conv_kernel_size'),
        ('n_cnn_mlp_layers', 'emb_dim'),
        ('emb_dim', 'mlp_hidden_dims'),
        ('mlp_hidden_dims', 'gate_hidden_dims'),
        ('use_residual', 'residual_hidden_dims'),
        ('pooling_type', 'pooler_mode'),
        ('pooling_type', 'att_hidden_dim'),
        ('pooler_mode', 'att_hidden_dim'),
        ('loss_fn', 'model_output_type'),
        ('loss_fn', 'focal_alpha'),
        ('loss_fn', 'focal_gamma'),
        ('lr', 'weight_decay'),
        ('lr', 'dropout_rate'),
        ('weight_decay', 'dropout_rate'),
        ('normalization', 'lr'),
        ('normalization', 'dropout_rate'),
        ('normalization', 'weight_decay'),
        ('regularization', 'weight_decay'),
        ('gnn_heads', 'gnn_layers'),
        ('gnn_graph_type', 'gnn_threshold'),
        ('gnn_layers', 'gnn_threshold'),
        ('lambda_negative_topk', 'negative_topk_frac'),
        ('lambda_positive_topk', 'positive_topk_frac'),
        ('lambda_positive_background', 'background_exclude_topk_frac'),
        ('lambda_top_background_separation', 'separation_topk_frac'),
        ('lambda_noisy_or', 'noisy_or_topk_frac'),
    ]

def score_weights_for_auto_pairs(metrics, metric_weights):
    weights = {}
    for metric in metrics:
        weights[metric] = metric_weights.get(metric, 1.0) if metric_weights else 1.0

    if weights:
        return weights

    if metric_weights:
        return metric_weights

    return parse_metric_weights([])

def select_related_hyperparameter_pairs(df, varying_hypers, metrics, metric_weights=None, max_pairs=12, min_gain=0.15):
    varying_names = [name for name, _ in varying_hypers]
    varying_set = set(varying_names)
    selected = []
    seen = set()

    def add_pair(pair):
        h1, h2 = pair
        if h1 not in varying_set or h2 not in varying_set:
            return
        key = tuple(sorted(pair))
        if key in seen:
            return
        seen.add(key)
        selected.append((h1, h2))

    for pair in default_related_hyperparameter_pairs():
        add_pair(pair)

    score_weights = score_weights_for_auto_pairs(metrics, metric_weights)
    df_score = df.copy()
    df_score['__composite_score__'] = compute_composite_trial_score(df_score, score_weights)

    if df_score['__composite_score__'].notna().sum() > 0 and len(varying_names) >= 2:
        auto_detected = detect_interesting_hyperparameter_pairs(
            df_score,
            hypers=varying_names,
            score_col='__composite_score__',
            max_pairs=max_pairs,
            min_unique=2,
            min_gain=min_gain,
        )

        for h1, h2, gain, *_ in auto_detected:
            add_pair((h1, h2))
            if len(selected) >= max_pairs:
                break

    return selected[:max_pairs]

def plot_auto_detected_hypers(df, metrics, output_dir, metric_weights=None, max_pairs=12, min_gain=0.15):
    if not metrics:
        metrics = get_available_metrics(df)

    metrics = [m for m in metrics if m in df.columns]
    if not metrics:
        print('No metrics available for auto plotting')
        return

    varying_hypers = detect_varying_hypers(df)
    if not varying_hypers:
        print('No varying hyperparameters detected across runs')
        return

    print('\nAuto-detected varying hyperparameters:')
    for hyper, n_unique in varying_hypers:
        print(f'- {hyper}: {n_unique} distinct values')

    for hyper, _ in varying_hypers:
        plot_data(df, [hyper], metrics, output_dir, compare=False, evolution=False)

    related_pairs = select_related_hyperparameter_pairs(
        df,
        varying_hypers=varying_hypers,
        metrics=metrics,
        metric_weights=metric_weights,
        max_pairs=max_pairs,
        min_gain=min_gain,
    )

    if not related_pairs:
        print('No related hyperparameter pairs detected for pair plots')
        return

    print('\nAuto-selected related hyperparameter pairs:')
    for h1, h2 in related_pairs:
        print(f'- {h1} + {h2}')
        plot_data(df, [h1, h2], metrics, output_dir, compare=False, evolution=False)

def aggregate_for_hypers(df, hypers, metrics):
    rows = []
    for _, row in df.iterrows():
        rec = {}
        missing_hyper = False
        for h in hypers:
            if h not in row:
                missing_hyper = True
                break
            rec[h] = normalize_param_value(row[h])
        if missing_hyper:
            continue

        has_metric = False
        for m in metrics:
            if m in row:
                rec[m] = row[m]
                has_metric = True
        if has_metric:
            rows.append(rec)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    for h in hypers:
        out[h] = out[h].apply(normalize_param_value)

    agg_dict = {m: 'mean' for m in metrics if m in out.columns}
    if not agg_dict:
        return pd.DataFrame()

    return out.groupby(hypers, dropna=False).agg(agg_dict).reset_index()

def metric_scalar_value(value):
    if isinstance(value, list) and value:
        try:
            _, last_value = sorted(value, key=lambda x: x[0])[-1]
            return float(last_value)
        except Exception:
            return np.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan

def extract_numeric_metric_series(df, metric):
    if metric not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return df[metric].apply(metric_scalar_value)

def is_surface_metric_name(metric):
    return metric.startswith(SURFACE_METRIC_PREFIXES)

def is_quality_metric_name(metric):
    name = metric.lower()
    return not any(token in name for token in QUALITY_METRIC_EXCLUDE_TOKENS)

def get_surface_metrics(df):
    surface_metrics = []
    for col in PROTEIN_REPORT_METRICS:
        if col not in df.columns:
            continue
        values = extract_numeric_metric_series(df, col)
        if values.notna().any():
            surface_metrics.append(col)
    return list(surface_metrics)

def get_binary_validation_metrics(df):
    candidates = [
        'val_auroc',
        'val_f1',
        'val_kappa',
        'val_accuracy',
        'val_precision',
        'val_recall',
        'val_loss',
    ]
    return [m for m in candidates if m in df.columns and extract_numeric_metric_series(df, m).notna().any()]

def sanitize_filename(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_')

def save_metric_relationship_plot(df, x_metric, y_metric, output_dir):
    x_values = extract_numeric_metric_series(df, x_metric)
    y_values = extract_numeric_metric_series(df, y_metric)
    valid = ~(x_values.isna() | y_values.isna())

    if valid.sum() < 3:
        print(f'Not enough runs for relationship plot: {x_metric} vs {y_metric}')
        return None

    x = x_values[valid].astype(float)
    y = y_values[valid].astype(float)

    pearson = x.corr(y, method='pearson') if x.nunique() > 1 and y.nunique() > 1 else np.nan
    spearman = x.corr(y, method='spearman') if x.nunique() > 1 and y.nunique() > 1 else np.nan

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, alpha=0.8)

    if x.nunique() > 1:
        coeffs = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, coeffs[0] * x_line + coeffs[1], linestyle='--', linewidth=1)

    ax.set_xlabel(x_metric)
    ax.set_ylabel(y_metric)
    ax.set_title(f'{y_metric} vs {x_metric}')
    subtitle = []
    if not pd.isna(pearson):
        subtitle.append(f'Pearson={pearson:.2f}')
    if not pd.isna(spearman):
        subtitle.append(f'Spearman={spearman:.2f}')
    if subtitle:
        ax.text(0.02, 0.98, ', '.join(subtitle), transform=ax.transAxes, va='top', ha='left')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'relationship_{sanitize_filename(x_metric)}_vs_{sanitize_filename(y_metric)}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f'Relationship plot saved at: {plot_path}')
    return {'x_metric': x_metric, 'y_metric': y_metric, 'pearson': pearson, 'spearman': spearman, 'n': int(valid.sum())}

def build_surface_hyperparameter_effects(df, surface_metrics):
    varying_hypers = [name for name, _ in detect_varying_hypers(df)]
    rows = []

    for metric in surface_metrics:
        metric_values = extract_numeric_metric_series(df, metric)
        if metric_values.notna().sum() < 2:
            continue

        higher_is_better = metric_higher_is_better(metric)

        for hyper in varying_hypers:
            if hyper not in df.columns:
                continue

            tmp = pd.DataFrame({
                'hyper_value': df[hyper].apply(lambda v: stringify_param_value(normalize_param_value(v))),
                'metric': metric_values,
            }).dropna(subset=['metric'])

            if tmp['hyper_value'].nunique(dropna=True) < 2:
                continue

            grouped = tmp.groupby('hyper_value', dropna=False)['metric'].agg(['mean', 'median', 'count']).reset_index()
            if grouped.empty:
                continue

            grouped = grouped.sort_values('mean', ascending=not higher_is_better)
            best = grouped.iloc[0]
            worst = grouped.iloc[-1]
            rows.append({
                'surface_metric': metric,
                'hyperparameter': hyper,
                'best_value': best['hyper_value'],
                'best_mean': float(best['mean']),
                'best_median': float(best['median']),
                'best_count': int(best['count']),
                'worst_value': worst['hyper_value'],
                'worst_mean': float(worst['mean']),
                'effect': float(abs(best['mean'] - worst['mean'])),
                'higher_is_better': higher_is_better,
            })

    return pd.DataFrame(rows)

def report_surface_hyperparameter_effects(df, surface_metrics, output_dir, top_k=5):
    effects = build_surface_hyperparameter_effects(df, surface_metrics)
    if effects.empty:
        print('No sufficient data to summarize protein/surface hyperparameter effects')
        return effects

    effects = effects.sort_values(['surface_metric', 'effect'], ascending=[True, False])
    csv_path = os.path.join(output_dir, 'surface_hyperparameter_effects.csv')
    effects.to_csv(csv_path, index=False)
    print(f'Protein/surface hyperparameter summary saved at: {csv_path}')

    print('\n=== PROTEIN/SURFACE METRIC HYPERPARAMETER EFFECTS ===')
    for metric in surface_metrics:
        metric_rows = effects[effects['surface_metric'] == metric].head(top_k)
        if metric_rows.empty:
            continue
        print(f'\n{metric}:')
        for _, row in metric_rows.iterrows():
            direction = 'higher' if row['higher_is_better'] else 'lower'
            print(
                f"- {row['hyperparameter']}: best {row['best_value']} "
                f"({direction} mean={row['best_mean']:.4f}, n={row['best_count']}), "
                f"worst {row['worst_value']} (mean={row['worst_mean']:.4f}), "
                f"effect={row['effect']:.4f}"
            )

    return effects

def select_surface_relationship_pairs(df, surface_metrics):
    direct_pairs = [
        ('val_auroc', 'val_patch_auroc'),
        ('val_f1', 'val_patch_f1'),
        ('val_kappa', 'val_patch_kappa'),
    ]

    selected = []
    seen = set()

    def add_pair(pair):
        x_metric, y_metric = pair
        if x_metric not in df.columns or y_metric not in df.columns:
            return
        if not extract_numeric_metric_series(df, x_metric).notna().any():
            return
        if not extract_numeric_metric_series(df, y_metric).notna().any():
            return
        key = (x_metric, y_metric)
        if key not in seen:
            seen.add(key)
            selected.append(key)

    for pair in direct_pairs:
        add_pair(pair)

    if 'val_auroc' in df.columns:
        for metric in surface_metrics:
            add_pair(('val_auroc', metric))

    return selected

def analyze_surface_metrics(df, output_dir, metric_weights=None, max_pairs=12, min_gain=0.15, top_k=5):
    surface_metrics = get_surface_metrics(df)
    if not surface_metrics:
        print('\nNo protein/surface metrics found. Run eval_vertex_metrics.py first for old trainings if you need val_patch_* metrics.')
        return

    surface_dir = os.path.join(output_dir, 'protein_metrics')
    relationship_dir = os.path.join(surface_dir, 'relationships')
    os.makedirs(surface_dir, exist_ok=True)
    os.makedirs(relationship_dir, exist_ok=True)

    print('\nProtein/surface metrics detected:')
    for metric in surface_metrics:
        print(f'- {metric}')

    plot_auto_detected_hypers(
        df,
        metrics=surface_metrics,
        output_dir=surface_dir,
        metric_weights=metric_weights,
        max_pairs=max_pairs,
        min_gain=min_gain,
    )

    report_surface_hyperparameter_effects(df, surface_metrics, surface_dir, top_k=top_k)

    relationship_rows = []
    for x_metric, y_metric in select_surface_relationship_pairs(df, surface_metrics):
        result = save_metric_relationship_plot(df, x_metric, y_metric, relationship_dir)
        if result is not None:
            relationship_rows.append(result)

    if relationship_rows:
        rel_df = pd.DataFrame(relationship_rows)
        rel_path = os.path.join(surface_dir, 'binary_vs_surface_metric_correlations.csv')
        rel_df.to_csv(rel_path, index=False)
        print(f'Binary/protein metric correlation summary saved at: {rel_path}')

def best_raw_metric_for_row(row, metric, min_epoch=3):
    value = row.get(metric)
    higher_is_better = metric_higher_is_better(metric)

    if isinstance(value, list) and value:
        candidates = []
        for step, metric_value in value:
            try:
                step_int = int(step)
                value_float = float(metric_value)
            except (TypeError, ValueError):
                continue
            if step_int >= min_epoch:
                candidates.append((step_int, value_float))

        if not candidates:
            return np.nan, np.nan

        key_fn = (lambda item: item[1]) if higher_is_better else (lambda item: -item[1])
        epoch, best_value = max(candidates, key=key_fn)
        return best_value, epoch

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), np.nan

    try:
        return float(value), np.nan
    except (TypeError, ValueError):
        return np.nan, np.nan

def print_metric_leaders_report(df, metrics=None, top_k=5, min_epoch=3):
    if metrics is None or len(metrics) == 0:
        metrics = [
            'val_auroc',
            'val_f1',
            'val_kappa',
            'val_loss',
            'val_patch_auroc',
            'val_patch_f1',
            'val_patch_kappa',
        ]

    available_metrics = [m for m in metrics if m in df.columns]
    if not available_metrics:
        print('\nNo metrics available for raw metric leader report')
        return

    print('\n=== RAW BEST BY METRIC ===')
    print('This report ignores the composite rank and shows the best raw epoch per metric.')

    for metric in available_metrics:
        rows = []
        for _, row in df.iterrows():
            best_value, best_epoch = best_raw_metric_for_row(row, metric, min_epoch=min_epoch)
            if pd.isna(best_value):
                continue
            rows.append({
                'dir': row.get('dir'),
                'best_value': best_value,
                'best_epoch': best_epoch,
            })

        if not rows:
            continue

        metric_df = pd.DataFrame(rows)
        metric_df = metric_df.sort_values(
            'best_value',
            ascending=not metric_higher_is_better(metric),
        ).head(top_k)

        print(f'\n{metric}:')
        for i, (_, row) in enumerate(metric_df.iterrows(), start=1):
            epoch_str = 'n/a' if pd.isna(row['best_epoch']) else int(row['best_epoch'])
            print(f'[{i}] {row["best_value"]:.4f} at epoch {epoch_str} | {row["dir"]}')

def save_heatmap(df_grouped, x, y, metric, output_dir):
    pivot = df_grouped.pivot(index=y, columns=x, values=metric)
    pivot = pivot.copy()
    pivot.index = [stringify_param_value(v) for v in pivot.index]
    pivot.columns = [stringify_param_value(v) for v in pivot.columns]

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 0.8), max(6, len(pivot.index) * 0.6)))
    im = ax.imshow(pivot.values, aspect='auto')
    plt.colorbar(im, ax=ax, label=metric)

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=90, ha='right', fontsize=8)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)

    ax.set_xlabel(x)
    ax.set_ylabel(y)
    plt.title(f'Heatmap: {metric} vs {x} and {y}')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'heatmap_{metric}_vs_{x}_{y}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f'Heatmap saved at: {plot_path}')

def save_numeric_numeric_surface(df_grouped, x, y, metric, output_dir):
    x_num = pd.to_numeric(df_grouped[x], errors='coerce')
    y_num = pd.to_numeric(df_grouped[y], errors='coerce')
    z_num = pd.to_numeric(df_grouped[metric], errors='coerce')
    valid = ~(x_num.isna() | y_num.isna() | z_num.isna())

    if valid.sum() < 3:
        print(f'Not enough numeric data for surface interpolation on {metric} vs {x} {y}')
        return

    xi = np.linspace(x_num[valid].min(), x_num[valid].max(), 50)
    yi = np.linspace(y_num[valid].min(), y_num[valid].max(), 50)
    xi, yi = np.meshgrid(xi, yi)
    zi = griddata((x_num[valid], y_num[valid]), z_num[valid], (xi, yi), method='linear')

    fig = go.Figure(data=[go.Surface(z=zi, x=xi, y=yi, colorscale='Viridis')])
    fig.update_layout(
        title=f'3D Surface: {metric} vs {x} and {y}',
        scene=dict(
            xaxis_title=x,
            yaxis_title=y,
            zaxis_title=metric
        ),
        autosize=False,
        width=800,
        height=800,
        margin=dict(l=65, r=50, b=65, t=90)
    )
    plot_path = os.path.join(output_dir, f'3d_surface_{metric}_vs_{x}_{y}.html')
    fig.write_html(plot_path)
    print(f'Interactive 3D plot saved at: {plot_path}')

def plot_data(df, hypers, metrics, output_dir, compare=False, evolution=False):
    if not hypers and not compare and not evolution:
        print('No hypers or compare/evolution specified')
        return

    if not metrics:
        metrics = get_available_metrics(df)

    os.makedirs(output_dir, exist_ok=True)

    if evolution:
        for index, row in df.iterrows():
            fig, ax = plt.subplots()
            for m in metrics:
                if m in row and isinstance(row[m], list):
                    steps, values = zip(*sorted(row[m]))
                    ax.plot(steps, values, label=m)
            ax.set_xlabel('Epoch/Step')
            ax.set_ylabel('Value')
            ax.legend()
            plt.title(f'Evolution for run: {row["dir"]}')
            plot_path = os.path.join(output_dir, f'evolution_{os.path.basename(row["dir"])}.png')
            plt.savefig(plot_path)
            plt.close()
            print(f'Evolution plot saved at: {plot_path}')
        return

    if compare:
        pairs = [('train_loss', 'val_loss'), ('train_accuracy', 'val_accuracy'), ('train_auroc', 'val_auroc'),
                 ('train_recall', 'val_recall'), ('train_precision', 'val_precision'), ('train_f1', 'val_f1'),
                 ('train_kappa', 'val_kappa')]
        for train_m, val_m in pairs:
            if train_m in df.columns and val_m in df.columns:
                fig, ax = plt.subplots()
                x_vals = pd.to_numeric(df[train_m], errors='coerce')
                y_vals = pd.to_numeric(df[val_m], errors='coerce')
                valid = ~(x_vals.isna() | y_vals.isna())
                if valid.sum() == 0:
                    plt.close()
                    continue

                if hypers and hypers[0] in df.columns:
                    color_raw = df[hypers[0]]
                    if is_numeric_like_series(color_raw):
                        c_vals = pd.to_numeric(color_raw, errors='coerce')
                        scatter = ax.scatter(x_vals[valid], y_vals[valid], c=c_vals[valid], cmap='viridis')
                        plt.colorbar(scatter, label=hypers[0])
                    else:
                        _, _, color_labels = prepare_axis_labels(color_raw)
                        unique_labels = list(dict.fromkeys(color_labels[valid].tolist()))
                        for lbl in unique_labels:
                            mask = valid & (color_labels == lbl)
                            ax.scatter(x_vals[mask], y_vals[mask], label=lbl)
                        ax.legend(title=hypers[0], fontsize=8)
                else:
                    ax.scatter(x_vals[valid], y_vals[valid])

                ax.set_xlabel(train_m)
                ax.set_ylabel(val_m)
                min_val = np.nanmin([x_vals[valid].min(), y_vals[valid].min()])
                max_val = np.nanmax([x_vals[valid].max(), y_vals[valid].max()])
                ax.plot([min_val, max_val], [min_val, max_val], 'r--')
                plt.title(f'{train_m} vs {val_m} (Overfit if points away from red line?)')
                plt.tight_layout()
                plot_path = os.path.join(output_dir, f'compare_{train_m}_vs_{val_m}.png')
                plt.savefig(plot_path)
                plt.close()
                print(f'Compare plot saved at: {plot_path}')

        if 'train_loss' in df and 'val_loss' in df:
            train_loss = pd.to_numeric(df['train_loss'], errors='coerce')
            val_loss = pd.to_numeric(df['val_loss'], errors='coerce')
            df_loss = df.copy()
            df_loss['loss_gap'] = val_loss - train_loss
            threshold = 0.1
            overfit = df_loss[df_loss['loss_gap'] > threshold]
            if not overfit.empty:
                print(f'Potential overfit (loss_gap > {threshold}):')
                cols = ['dir', 'loss_gap']
                if 'lr' in overfit.columns:
                    cols.append('lr')
                print(overfit[cols])

    else:
        if hypers:
            df_grouped = aggregate_for_hypers(df, hypers, metrics)
            if df_grouped.empty:
                print('No data available for the requested hypers/metrics')
                return
        else:
            df_grouped = df.copy()

        if len(hypers) == 1:
            x = hypers[0]
            if x not in df_grouped.columns:
                print(f'Hyper {x} not found in data')
                return

            x_series = df_grouped[x].apply(normalize_param_value)
            x_numeric = is_numeric_like_series(x_series)

            if x_numeric:
                x_plot = pd.to_numeric(x_series, errors='coerce')
                x_ticks = None
                x_ticklabels = None
            else:
                x_plot, categories, _ = prepare_axis_labels(x_series)
                x_ticks = np.arange(len(categories))
                x_ticklabels = categories

            fig, ax = plt.subplots(figsize=(12, 6))
            plotted_any = False
            for m in metrics:
                if m not in df_grouped.columns:
                    continue
                y_vals = pd.to_numeric(df_grouped[m], errors='coerce')
                valid = ~(pd.isna(x_plot) | y_vals.isna())
                if valid.sum() == 0:
                    continue
                if x_numeric:
                    order = np.argsort(x_plot[valid].values)
                    ax.plot(x_plot[valid].values[order], y_vals[valid].values[order], label=m, marker='o')
                else:
                    ax.plot(x_plot[valid].values, y_vals[valid].values, label=m, marker='o')
                plotted_any = True

            if not plotted_any:
                plt.close()
                print('No plottable metrics found for the selected hyper')
                return

            ax.set_xlabel(x)
            ax.set_ylabel('Metrics')
            ax.legend()
            plt.title(f'Metrics vs {x}')
            if not x_numeric:
                ax.set_xticks(x_ticks)
                ax.set_xticklabels(x_ticklabels, rotation=90, ha='right', fontsize=8)
            else:
                plt.xticks(rotation=90, ha='right', fontsize=8)
            plt.tight_layout()
            plot_path = os.path.join(output_dir, f'metrics_vs_{x}.png')
            plt.savefig(plot_path)
            plt.close()
            print(f'Plot saved at: {plot_path}')

        elif len(hypers) == 2:
            x, y = hypers
            if x not in df_grouped.columns or y not in df_grouped.columns:
                print(f'Hypers {x}, {y} not found in data')
                return

            x_series = df_grouped[x].apply(normalize_param_value)
            y_series = df_grouped[y].apply(normalize_param_value)

            x_numeric = is_numeric_like_series(x_series)
            y_numeric = is_numeric_like_series(y_series)

            for m in metrics:
                if m not in df_grouped.columns:
                    continue

                if x_numeric and y_numeric:
                    save_numeric_numeric_surface(df_grouped, x, y, m, output_dir)
                    save_heatmap(df_grouped, x, y, m, output_dir)
                else:
                    save_heatmap(df_grouped, x, y, m, output_dir)

        else:
            for pair in combinations(hypers, 2):
                x, y = pair
                subset_metrics = [m for m in metrics if m in df.columns]
                df_grouped_pair = aggregate_for_hypers(df, [x, y], subset_metrics)
                if df_grouped_pair.empty:
                    print(f'No data available for pair {x}, {y}')
                    continue

                x_series = df_grouped_pair[x].apply(normalize_param_value)
                y_series = df_grouped_pair[y].apply(normalize_param_value)
                x_numeric = is_numeric_like_series(x_series)
                y_numeric = is_numeric_like_series(y_series)

                for m in subset_metrics:
                    if m not in df_grouped_pair.columns:
                        continue
                    if x_numeric and y_numeric:
                        save_numeric_numeric_surface(df_grouped_pair, x, y, m, output_dir)
                        save_heatmap(df_grouped_pair, x, y, m, output_dir)
                    else:
                        save_heatmap(df_grouped_pair, x, y, m, output_dir)

def recommend_trials(df, k=10):
    scores = []
    priority_metrics = [
        'val_auroc',
        'val_loss',
        'val_f1',
        'val_kappa',
        'val_recall',
        'val_precision',
        'val_accuracy',
        'val_patch_auroc',
        'val_patch_f1',
        'val_patch_kappa',
    ]
    best_metric = next((m for m in priority_metrics if m in df.columns), None)
    if not best_metric:
        print('No suitable metric for recommendation (need evolution data for val_auroc/loss/etc.)')
        return

    is_loss_like = 'loss' in best_metric

    for index, row in df.iterrows():
        metric_col = best_metric if best_metric in row else best_metric + '_last'
        if metric_col not in row or not isinstance(row[metric_col], list) or len(row[metric_col]) < 10:
            continue

        steps, values = zip(*sorted(row[metric_col]))
        steps = np.array(steps)
        values = np.array(values)

        ema_values = pd.Series(values).ewm(alpha=0.3).mean().values

        slope_global, _ = np.polyfit(steps, ema_values, 1)
        if is_loss_like:
            slope_global = -slope_global

        recent_idx = int(len(steps) * 0.7)
        slope_recent, _ = np.polyfit(steps[recent_idx:], ema_values[recent_idx:], 1)
        if is_loss_like:
            slope_recent = -slope_recent

        deltas = np.diff(ema_values)
        if is_loss_like:
            percent_improving = (deltas < 0).mean()
        else:
            percent_improving = (deltas > 0).mean()
        var_deltas = np.var(deltas)

        overfit_gap = 0
        train_metric = best_metric.replace('val_', 'train_')
        train_col = train_metric if train_metric in row else train_metric + '_last'
        if train_col in row and isinstance(row[train_col], list):
            _, train_values = zip(*sorted(row[train_col]))
            train_ema = pd.Series(train_values).ewm(alpha=0.3).mean().values
            gap = np.mean(ema_values[-5:] - train_ema[-5:]) if is_loss_like else np.mean(train_ema[-5:] - ema_values[-5:])
            overfit_gap = max(gap, 0)

        if (is_loss_like and slope_global < -0.05) or (not is_loss_like and slope_global < 0.01):
            continue

        score = (0.5 * slope_global + 0.3 * slope_recent) * percent_improving
        score /= (1 + 5 * var_deltas)
        score /= (1 + 3 * overfit_gap)
        if (is_loss_like and slope_global > 0) or (not is_loss_like and slope_global > 0):
            final_val = ema_values[-1]
            score += 0.2 * (1 / (final_val + 1e-6) if is_loss_like else final_val)

        secondary_candidates = ['val_loss', 'val_auroc', 'val_f1', 'val_kappa']
        secondary_metric = next((m for m in secondary_candidates if m != best_metric and m in df.columns), None)
        if secondary_metric is not None:
            sec_col = secondary_metric if secondary_metric in row else secondary_metric + '_last'
            if sec_col in row and isinstance(row[sec_col], list):
                sec_steps, sec_values = zip(*sorted(row[sec_col]))
                sec_ema = pd.Series(sec_values).ewm(alpha=0.3).mean().values
                sec_slope, _ = np.polyfit(sec_steps, sec_ema, 1)
                sec_is_loss = 'loss' in secondary_metric
                sec_slope_adj = -sec_slope if sec_is_loss else sec_slope
                score += 0.2 * sec_slope_adj

        scores.append((row['dir'], score, slope_global, slope_recent, percent_improving, var_deltas, overfit_gap))

    if scores:
        top_k = sorted(scores, key=lambda x: x[1], reverse=True)[:k]
        print(f'Top {k} promising trials to continue (high composite score: trend + stability - penalties):')
        for dir_path, score, s_g, s_r, p_imp, var_d, gap in top_k:
            print(f'- Dir: {dir_path}, Score: {score:.4f}, Global slope: {s_g:.4f}, Recent slope: {s_r:.4f}, % Improving: {p_imp:.2f}, Delta Var: {var_d:.4f}, Overfit Gap: {gap:.4f}')
    else:
        print('No enough data for recommendations')

def suggest_hyper_ranges(df, metric_weights, top_percentile=0.2, pair_top_k=8):
    df_work = df.copy()

    if '_hyperparameter_names' not in df.columns:
        print("Column '_hyperparameter_names' not found. Re-run with updated collect_data().")
        return

    hyper_names = set()
    for v in df['_hyperparameter_names']:
        if isinstance(v, list):
            hyper_names.update(v)

    hypers = [h for h in sorted(hyper_names) if h in df.columns]
    if not hypers:
        print('No hyperparameters found for suggestion')
        return

    df_work['__composite_score__'] = compute_composite_trial_score(df_work, metric_weights)

    if df_work['__composite_score__'].notna().sum() == 0:
        print('No sufficient data for hyper range suggestion')
        return

    df_ranked = df_work.sort_values('__composite_score__', ascending=False)
    top_n = max(int(len(df_ranked) * top_percentile), 1)
    top_df = df_ranked.head(top_n)

    suggestions = {}

    for hyper in hypers:
        series = df[hyper].apply(normalize_param_value)

        if series.nunique(dropna=True) < 2:
            continue

        top_series = top_df[hyper].apply(normalize_param_value)

        series_num = pd.to_numeric(series, errors='coerce')
        is_numeric_hyper = series_num.notna().all()

        if is_numeric_hyper:
            top_num = pd.to_numeric(top_series, errors='coerce').dropna()
            if len(top_num) == 0:
                continue

            if np.allclose(top_num, np.round(top_num)):
                top_values = sorted(set(int(v) for v in top_num.tolist()))
                suggestions[hyper] = f'Suggested values: {top_values} (top {top_percentile*100:.0f}% by composite score)'
            else:
                min_val, max_val = top_num.min(), top_num.max()
                suggestions[hyper] = f'Suggested range: [{min_val:.4f}, {max_val:.4f}] (top {top_percentile*100:.0f}% by composite score)'

            corr_df = pd.DataFrame({
                hyper: series_num,
                '__composite_score__': df_work['__composite_score__']
            }).dropna()

            if len(corr_df) >= 2 and corr_df[hyper].nunique() > 1:
                corr = corr_df.corr(numeric_only=True).loc[hyper, '__composite_score__']
                suggestions[hyper] += f' (corr with composite score: {corr:.2f})'
        else:
            top_values = [stringify_param_value(v) for v in top_series.tolist()]
            top_values = list(dict.fromkeys(top_values))
            suggestions[hyper] = f'Suggested values: {top_values} (top {top_percentile*100:.0f}% by composite score)'

    if suggestions:
        print('Suggested narrowed hyperparameter ranges/intervals:')
        for hyper, sugg in suggestions.items():
            print(f'- {hyper}: {sugg}')
    else:
        print('No sufficient data for hyper range suggestions')

    manual_candidate_pairs = [
        ('rho', 'theta'),
        ('gnn_heads', 'gnn_layers'),
        ('rho', 'n_rotations'),
        ('inst_pooling_type', 'emb_pooling_type'),
        ('gnn_graph_type', 'gnn_threshold'),
        ('normalization', 'lr'),
        ('normalization', 'dropout_rate'),
    ]

    available_manual_pairs = [(a, b) for a, b in manual_candidate_pairs if a in hypers and b in hypers]

    pair_rows = []
    for _, row in df_work.iterrows():
        rec = {'__composite_score__': row['__composite_score__']}
        for h in hypers:
            rec[h] = normalize_param_value(row[h]) if h in row else None
        pair_rows.append(rec)

    pair_df = pd.DataFrame(pair_rows)

    auto_detected = detect_interesting_hyperparameter_pairs(
        pair_df,
        hypers=hypers,
        score_col='__composite_score__',
        max_pairs=10,
        min_unique=2,
        min_gain=0.15
    )

    auto_pairs = [(h1, h2) for h1, h2, _, _, _, _ in auto_detected]

    final_pairs = []
    seen = set()

    for p in available_manual_pairs + auto_pairs:
        key = tuple(sorted(p))
        if key not in seen:
            seen.add(key)
            final_pairs.append(p)

    if final_pairs:
        print('\nSuggested hyperparameter pairs:')

        for h1, h2 in final_pairs:
            grouped = pair_df.groupby([h1, h2], dropna=False)['__composite_score__'].mean().reset_index()
            grouped = grouped.sort_values('__composite_score__', ascending=False).head(pair_top_k)

            if grouped.empty:
                continue

            auto_info = next(((g, v12, v1, v2) for a, b, g, v12, v1, v2 in auto_detected if {a, b} == {h1, h2}), None)

            if auto_info is not None:
                gain, var12, var1, var2 = auto_info
                print(f'- {h1} + {h2} (auto-detected interaction gain={gain:.2f}) :')
            else:
                print(f'- {h1} + {h2}:')

            combos = []
            for _, r in grouped.iterrows():
                v1 = stringify_param_value(r[h1])
                v2 = stringify_param_value(r[h2])
                s = r['__composite_score__']
                combos.append(f'({h1}={v1}, {h2}={v2}) score={s:.4f}')

            for c in combos:
                print(f'    {c}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Analyze TensorBoard logs and plot hypers vs metrics')
    parser.add_argument('--base_dir', type=str, default=os.environ.get('MODERN_MASIF_HOME', '.') + '/trained_models/MaSIF_site', help='Base dir for trained models')
    parser.add_argument('--hypers', nargs='+', default=[], help='Hypers to plot, e.g. lr rho fcs_dims. If omitted, all varying hypers are plotted automatically.')
    parser.add_argument('--metrics', nargs='+', default=[], help='Metrics to show, e.g. val_accuracy val_loss')
    parser.add_argument('--output_dir', type=str, default='plots', help='Dir to save plots (default: plots)')
    parser.add_argument('--compare', action='store_true', help='Plot train vs val comparisons for overfitting')
    parser.add_argument('--evolution', action='store_true', help='Plot evolution curves per run (train/val over steps)')
    parser.add_argument('--recommend_k', type=int, default=0, help='Recommend top K trials to continue (default 0, use >0 to activate)')
    parser.add_argument('--summary_mode', choices=['last', 'best'], default='best', help='Cómo resumir cada run: último epoch o mejor epoch compuesto')
    parser.add_argument('--selection_metrics', nargs='*', default=[], help='Métricas y pesos para elegir mejor epoch/modelo. Ej: val_auroc=3 val_f1=2 val_kappa=2 val_loss=2')
    parser.add_argument('--min_epoch', type=int, default=3, help='Epoch mínimo a considerar para evitar seleccionar picos muy tempranos')
    parser.add_argument('--smooth_alpha', type=float, default=0.3, help='Alpha del EMA para suavizar curvas al seleccionar el mejor epoch')
    parser.add_argument('--best_top_k', type=int, default=5, help='Cuántos mejores modelos mostrar en el ranking final')
    parser.add_argument('--export_best_csv', type=str, default='', help='CSV donde exportar el ranking de mejores modelos')
    parser.add_argument('--auto_pair_top_k', type=int, default=12, help='Máximo de pares de hiperparámetros a plotear cuando --hypers no se indica')
    parser.add_argument('--auto_pair_min_gain', type=float, default=0.15, help='Ganancia mínima para considerar interesante un par auto-detectado')
    parser.add_argument('--protein_metric_top_k', type=int, default=5, help='Cuantos hiperparametros destacados mostrar por metrica de proteina/superficie')
    parser.add_argument('--metric_leader_top_k', type=int, default=5, help='Cuantos runs mostrar en el ranking crudo por metrica')
    parser.add_argument('--leader_metrics', nargs='*', default=[], help='Metricas para el ranking crudo por metrica. Si se omite, usa AUROC/F1/kappa/loss y val_patch_* principales')

    args = parser.parse_args()

    need_series = args.evolution or args.recommend_k > 0 or args.summary_mode == 'best'
    df = collect_data(args.base_dir, evolution=need_series)
    print('Collected data:')
    print(df)

    metric_weights = parse_metric_weights(args.selection_metrics)

    if args.summary_mode == 'best':
        df_summary = materialize_best_epoch_summary(
            df,
            metric_weights=metric_weights,
            min_epoch=args.min_epoch,
            smooth_alpha=args.smooth_alpha
        )
    else:
        df_summary = df.copy()
        for col in df_summary.columns:
            if col.startswith(METRIC_PREFIXES):
                def extract_last(v):
                    if isinstance(v, list) and v:
                        return v[-1][1]
                    elif isinstance(v, (float, int)):
                        return v
                    else:
                        return np.nan
                df_summary[col] = df_summary[col].apply(extract_last)

    print('\nSummary dataframe:')
    print(df_summary)

    print_metric_leaders_report(
        df,
        metrics=args.leader_metrics,
        top_k=args.metric_leader_top_k,
        min_epoch=args.min_epoch,
    )

    if args.hypers or args.compare:
        plot_data(df_summary, args.hypers, args.metrics, args.output_dir, compare=args.compare, evolution=False)
    else:
        plot_auto_detected_hypers(
            df_summary,
            metrics=args.metrics,
            output_dir=args.output_dir,
            metric_weights=metric_weights,
            max_pairs=args.auto_pair_top_k,
            min_gain=args.auto_pair_min_gain,
        )

    if args.evolution:
        plot_data(df, args.hypers, args.metrics, args.output_dir, compare=False, evolution=True)

    analyze_surface_metrics(
        df_summary,
        output_dir=args.output_dir,
        metric_weights=metric_weights,
        max_pairs=args.auto_pair_top_k,
        min_gain=args.auto_pair_min_gain,
        top_k=args.protein_metric_top_k,
    )

    if args.recommend_k > 0:
        recommend_trials(df, k=args.recommend_k)

    suggest_hyper_ranges(df_summary, metric_weights=metric_weights)

    if args.summary_mode == 'best':
        df_ranked = rank_best_models(df_summary, metric_weights, top_k=args.best_top_k)
        print_best_models_report(df_ranked)

        if args.export_best_csv:
            df_ranked.to_csv(args.export_best_csv, index=False)
            print(f'Ranking exportado a: {args.export_best_csv}')
