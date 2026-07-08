import os
import ast
import torch
import numpy as np
import pandas as pd
import lightning as L

from torch import nn

def _normalize_param_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return tuple(_normalize_param_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_normalize_param_value(v) for v in value)
    return value

def _try_parse_scalar(value_str):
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

def _parse_list_value(value_str: str):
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
                items.append(_try_parse_scalar(line[1:].strip()))
            else:
                items.append(_try_parse_scalar(line))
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
            return [_try_parse_scalar(p) for p in parts]

    return _try_parse_scalar(stripped)

def _parse_event_file(event_path, evolution=False):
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
                if tag.startswith(('val_', 'train_')):
                    if evolution:
                        if tag not in metrics_series:
                            metrics_series[tag] = []
                        metrics_series[tag].append((step, value))
                    else:
                        last_metrics[tag] = value

    if evolution:
        return metrics_series
    return last_metrics

def _read_training_params(params_path):
    hypers = {}
    current_key = None
    current_value_lines = []

    with open(params_path, 'r') as f:
        for line in f:
            line = line.rstrip()
            if ':' in line and not line.strip().startswith('-'):
                if current_key:
                    value = '\n'.join(current_value_lines).strip()
                    hypers[current_key] = _normalize_param_value(_parse_list_value(value))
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
        hypers[current_key] = _normalize_param_value(_parse_list_value(value))

    return hypers

def _collect_data(base_dir, evolution=False):
    data = []
    for root, dirs, files in os.walk(base_dir):
        if 'hparams.yaml' in files:
            params_path = os.path.join(root, 'hparams.yaml')
            hypers = _read_training_params(params_path)
            event_files = [f for f in files if 'tfevents' in f]
            if event_files:
                event_path = os.path.join(root, event_files[0])
                if evolution:
                    metrics = _parse_event_file(event_path, evolution=True)
                else:
                    metrics = _parse_event_file(event_path)

                combined = {**hypers, **metrics}
                combined['dir'] = root
                combined['_hyperparameter_names'] = list(hypers.keys())
                data.append(combined)
    df = pd.DataFrame(data)
    return df

def _recommend_trials(df, k=10):
    scores = []
    priority_metrics = ['val_auroc', 'val_loss', 'val_f1', 'val_kappa', 'val_recall', 'val_precision', 'val_accuracy']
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
        return top_k
    else:
        return []

def test_model(
        model: nn.Module,
        dataset: L.LightningDataModule,
        trains_path: str,
        device: torch.device,
        patches_batch_size: int,
        k: int
    ):

    if k <= 0: 
        k = 5

    df = _collect_data(trains_path)
    recommendations = _recommend_trials(df, k)

    for dir, score, slope_global, slope_recent, percent_improving, var_deltas, overfit_gap in recommendations:
        print(f"Recommended trial: {dir} with score {score:.4f} (global slope: {slope_global:.4f}, recent slope: {slope_recent:.4f}, percent improving: {percent_improving:.2%}, var deltas: {var_deltas:.6f}, overfit gap: {overfit_gap:.6f})")
        checkpoint_path = os.path.join(dir, 'checkpoints', 'best.ckpt')
        if os.path.exists(checkpoint_path):
            print(f"Loading model from {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(state_dict['state_dict'])
            model.to(device)
            model.eval()
        else:
            print(f"No checkpoint found at {checkpoint_path}, skipping this trial.")