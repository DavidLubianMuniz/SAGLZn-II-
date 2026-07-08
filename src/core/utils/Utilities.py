import os
import re
import ast
import math
import torch
import numpy as np

from core.enums.ModelOutput import ModelOutput

# --- Private helper functions ---

def _parse_scalar(value: str):
    value = value.strip()

    if value == '':
        return ''

    if value.lower() == 'null':
        return None

    if value.lower() in ('true', 'false'):
        return value.lower() == 'true'

    try:
        if re.match(r'^-?\d+$', value):
            return int(value)
    except:
        pass

    try:
        if re.match(r'^-?\d+(\.\d+)?(e[+-]?\d+)?$', value.lower()):
            return float(value)
    except:
        pass

    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        try:
            return ast.literal_eval(value)
        except:
            return value[1:-1]

    return value

# --- Public functions ---

def models_return(bag_logits, patch_logits, bag_embed, patch_embeddings, return_mode, eps):
    if return_mode == ModelOutput.PROBABILITIES:
        if bag_logits is not None:
            bag_logits = torch.sigmoid(bag_logits)
            bag_logits = bag_logits.clamp(eps, 1.0 - eps)

        if patch_logits is not None:
            patch_logits = torch.sigmoid(patch_logits)
            patch_logits = patch_logits.clamp(eps, 1.0 - eps)

    return bag_logits, patch_logits, bag_embed, patch_embeddings

def resolve_hidden_dims(input_dim, output_dim, n_hidden_layers):
    if n_hidden_layers < 0:
        raise ValueError("hidden_dims as int must be >= 0")

    if n_hidden_layers == 0:
        return []

    dims = []
    for i in range(1, n_hidden_layers + 1):
        value = input_dim + (output_dim - input_dim) * (i / (n_hidden_layers + 1))

        if output_dim > input_dim:
            dim = math.ceil(value)
        else:
            dim = math.floor(value)

        lower = min(input_dim, output_dim)
        upper = max(input_dim, output_dim)
        dim   = max(lower, min(dim, upper))

        dims.append(dim)

    return dims

def read_logs(event_path: str, epoch_tag: str = 'epoch'):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise ImportError(
            "read_logs requires tensorboard. Install it with `pip install tensorboard`."
        ) from exc

    ea = EventAccumulator(event_path)
    ea.Reload()

    scalar_tags = ea.Tags().get('scalars', [])
    if not scalar_tags:
        return []

    per_tag_events = {}
    all_records = []

    for tag in scalar_tags:
        events = ea.Scalars(tag)
        per_tag_events[tag] = events

        for e in events:
            all_records.append({
                'tag': tag,
                'step': int(e.step),
                'value': float(e.value)
            })

    epoch_by_step = {}

    if epoch_tag in per_tag_events:
        for e in per_tag_events[epoch_tag]:
            epoch_by_step[int(e.step)] = int(round(float(e.value)))

    grouped = {}

    if epoch_by_step:
        sorted_epoch_steps = sorted(epoch_by_step.keys())

        def resolve_epoch(step):
            if step in epoch_by_step:
                return epoch_by_step[step]

            candidate = None
            for s in sorted_epoch_steps:
                if s <= step:
                    candidate = s
                else:
                    break

            if candidate is not None:
                return epoch_by_step[candidate]

            return None

        for rec in all_records:
            epoch = resolve_epoch(rec['step'])
            if epoch is None:
                continue

            if epoch not in grouped:
                grouped[epoch] = {
                    'epoch': epoch,
                    'steps': [],
                    'metrics': {},
                    'raw_events': []
                }

            grouped[epoch]['steps'].append(rec['step'])
            grouped[epoch]['metrics'][rec['tag']] = rec['value']
            grouped[epoch]['raw_events'].append({
                'step': rec['step'],
                'tag': rec['tag'],
                'value': rec['value']
            })

    else:
        for rec in all_records:
            epoch = rec['step']

            if epoch not in grouped:
                grouped[epoch] = {
                    'epoch': epoch,
                    'steps': [],
                    'metrics': {},
                    'raw_events': []
                }

            grouped[epoch]['steps'].append(rec['step'])
            grouped[epoch]['metrics'][rec['tag']] = rec['value']
            grouped[epoch]['raw_events'].append({
                'step': rec['step'],
                'tag': rec['tag'],
                'value': rec['value']
            })

    result = []
    for epoch in sorted(grouped.keys()):
        item = grouped[epoch]
        item['steps'] = sorted(set(item['steps']))
        result.append(item)

    return result

def parse_params(path: str) -> dict:
    params = {}

    def _normalize_loss_hint(raw_loss):
        if raw_loss is None:
            return 'bce'

        text = str(raw_loss).strip()
        if text == '':
            return 'bce'

        normalized = text.lower().replace('-', '_')
        aliases = {
            'object': 'bce',
            'none': 'bce',
            'null': 'bce',
            'bceloss': 'bce',
            'binary_cross_entropy': 'bce',
            'bcewithlogitsloss': 'bce_logits',
            'binary_cross_entropy_with_logits': 'bce_logits',
            'focalloss': 'focal',
            'binaryfocalloss': 'focal',
        }

        return aliases.get(normalized, text)

    current_key = None
    current_list = None
    skip_loss_block = False

    with open(path, 'r', encoding='utf-8') as f:
        for raw_line in f:
            line = raw_line.rstrip('\n')

            if not line.strip():
                continue

            indent = len(line) - len(line.lstrip(' '))
            stripped = line.strip()

            if skip_loss_block:
                if indent > 0:
                    continue
                skip_loss_block = False

            if indent == 0 and ':' in stripped and not stripped.startswith('-'):
                if current_key is not None and current_list is not None:
                    params[current_key] = current_list
                    current_list = None

                key, value = stripped.split(':', 1)
                key = key.strip()
                value = value.strip()

                if key == 'loss_fn':
                    match = re.search(r'\.([A-Za-z0-9_]+)$', value)
                    parsed_loss = match.group(1) if match else value
                    params[key] = _normalize_loss_hint(parsed_loss)
                    current_key = None
                    current_list = None
                    skip_loss_block = True
                    continue

                current_key = key

                if value == '':
                    current_list = []
                else:
                    params[key] = _parse_scalar(value)
                    current_key = None
                    current_list = None

            elif stripped.startswith('-'):
                if current_list is not None:
                    item = stripped[1:].strip()
                    current_list.append(_parse_scalar(item))

            else:
                continue

    if current_key is not None and current_list is not None:
        params[current_key] = current_list

    return params

def recommend_top_k(
    trains_root_dir: str,
    k: int = 5,
    epoch_tag: str = 'epoch'
):
    # internal helpers

    def _safe_float(x):
        try:
            if x is None:
                return None
            return float(x)
        except:
            return None

    def _is_finite(x):
        return x is not None and np.isfinite(x)

    def _get_metric(epoch_item, metric_name):
        return _safe_float(epoch_item.get('metrics', {}).get(metric_name, None))

    def _extract_series(epochs, metric_name):
        out = []
        for item in epochs:
            epoch_idx = item.get('epoch', None)
            value = _get_metric(item, metric_name)
            if epoch_idx is not None and _is_finite(value):
                out.append((int(epoch_idx), float(value)))
        return out

    def _ema(values, alpha=0.3):
        if len(values) == 0:
            return np.array([])
        out = np.zeros(len(values), dtype=float)
        out[0] = values[0]
        for i in range(1, len(values)):
            out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
        return out

    def _compute_slopes(series, higher_is_better=True):
        if len(series) < 2:
            return 0.0, 0.0

        xs = np.array([p[0] for p in series], dtype=float)
        ys = np.array([p[1] for p in series], dtype=float)
        ys = _ema(ys, alpha=0.3)

        if len(xs) < 2:
            return 0.0, 0.0

        global_slope = np.polyfit(xs, ys, 1)[0]

        recent_start = max(0, int(len(xs) * 0.7))
        if len(xs[recent_start:]) >= 2:
            recent_slope = np.polyfit(xs[recent_start:], ys[recent_start:], 1)[0]
        else:
            recent_slope = global_slope

        if not higher_is_better:
            global_slope = -global_slope
            recent_slope = -recent_slope

        return float(global_slope), float(recent_slope)

    def _normalize_array(values, higher_is_better=True):
        values = np.array(values, dtype=float)
        if len(values) == 0:
            return values

        vmin = np.nanmin(values)
        vmax = np.nanmax(values)

        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return np.zeros_like(values)

        if np.isclose(vmin, vmax):
            norm = np.full_like(values, 0.5, dtype=float)
        else:
            norm = (values - vmin) / (vmax - vmin)

        if not higher_is_better:
            norm = 1.0 - norm

        return norm

    def _resolve_event_file(logs_dir):
        if not os.path.isdir(logs_dir):
            return None

        candidates = []
        for fname in os.listdir(logs_dir):
            if fname.startswith('events.out.tfevents'):
                candidates.append(os.path.join(logs_dir, fname))

        if not candidates:
            return None

        candidates.sort()
        return candidates[0]

    def _resolve_checkpoint(checkpoints_dir):
        if not os.path.isdir(checkpoints_dir):
            return {
                'best': None,
                'last': None,
                'selected': None,
                'selected_type': None,
            }

        ckpt_files = [
            os.path.join(checkpoints_dir, fname)
            for fname in os.listdir(checkpoints_dir)
            if fname.endswith('.ckpt') and os.path.isfile(os.path.join(checkpoints_dir, fname))
        ]

        if not ckpt_files:
            return {
                'best': None,
                'last': None,
                'selected': None,
                'selected_type': None,
            }

        last_ckpt = None
        best_candidates = []

        for path in ckpt_files:
            name = os.path.basename(path)
            if name == 'last.ckpt':
                last_ckpt = path
            else:
                best_candidates.append(path)

        best_ckpt = None

        if len(best_candidates) == 1:
            best_ckpt = best_candidates[0]
        elif len(best_candidates) > 1:
            best_candidates.sort(key=os.path.getmtime, reverse=True)
            best_ckpt = best_candidates[0]
            print(f'[WARN] Multiple "best" checkpoints in {checkpoints_dir}. Using the most recent: {best_ckpt}')

        selected = best_ckpt if best_ckpt is not None else last_ckpt
        if selected == best_ckpt and selected is not None:
            selected_type = 'best'
        elif selected == last_ckpt and selected is not None:
            selected_type = 'last'
        else:
            selected_type = None

        return {
            'best': best_ckpt,
            'last': last_ckpt,
            'selected': selected,
            'selected_type': selected_type,
        }

    def _compute_gap_penalty(train_val, val_val):
        if not _is_finite(train_val) or not _is_finite(val_val):
            return 0.0

        gap = float(train_val - val_val)

        if gap > 0:
            return abs(gap) * 1.5
        else:
            return abs(gap) * 0.5

    def _compute_epoch_score(epoch_item, series_cache):
        epoch_idx = int(epoch_item['epoch'])

        val_auroc = _get_metric(epoch_item, 'val_auroc')
        val_kappa = _get_metric(epoch_item, 'val_kappa')
        val_f1 = _get_metric(epoch_item, 'val_f1')
        val_loss = _get_metric(epoch_item, 'val_loss_epoch')

        train_auroc = _get_metric(epoch_item, 'train_auroc')
        train_kappa = _get_metric(epoch_item, 'train_kappa')
        train_f1 = _get_metric(epoch_item, 'train_f1')
        train_loss = _get_metric(epoch_item, 'train_loss_epoch')

        metric_values = {}
        for metric_name in ['val_auroc', 'val_kappa', 'val_f1', 'val_loss_epoch']:
            vals = []
            for e in series_cache['epochs']:
                mv = _get_metric(e, metric_name)
                if _is_finite(mv):
                    vals.append(mv)
            metric_values[metric_name] = vals

        score = 0.0
        weight_sum = 0.0

        for metric_name, weight, higher_is_better in [
            ('val_auroc', 3.0, True),
            ('val_kappa', 2.5, True),
            ('val_f1', 2.0, True),
            ('val_loss_epoch', 2.5, False),
        ]:
            current = _get_metric(epoch_item, metric_name)
            vals = metric_values[metric_name]

            if _is_finite(current) and len(vals) > 0:
                norm_vals = _normalize_array(vals, higher_is_better=higher_is_better)

                # localizamos el índice del epoch actual entre los epochs con esa métrica
                valid_epoch_items = [e for e in series_cache['epochs'] if _is_finite(_get_metric(e, metric_name))]
                idx = None
                for i, e in enumerate(valid_epoch_items):
                    if int(e['epoch']) == epoch_idx:
                        idx = i
                        break

                if idx is not None and idx < len(norm_vals):
                    score += weight * float(norm_vals[idx])
                    weight_sum += weight

        gap_penalty = 0.0
        gap_penalty += _compute_gap_penalty(train_auroc, val_auroc)
        gap_penalty += _compute_gap_penalty(train_kappa, val_kappa)
        gap_penalty += _compute_gap_penalty(train_f1, val_f1)

        if _is_finite(train_loss) and _is_finite(val_loss):
            gap_penalty += abs(val_loss - train_loss) * 1.0


        maturity = 1.0 - math.exp(-(epoch_idx + 1) / 4.0)
        maturity = max(0.2, min(1.0, maturity))

        # Score final intra-run
        if weight_sum > 0:
            score = score / weight_sum

        score = score * maturity
        score = score - 0.25 * gap_penalty

        return float(score)

    def _compute_run_score(epochs):
        if not epochs:
            return None

        series_cache = {'epochs': epochs}

        epoch_scores = []
        for epoch_item in epochs:
            s = _compute_epoch_score(epoch_item, series_cache)
            epoch_scores.append((int(epoch_item['epoch']), s))

        if not epoch_scores:
            return None

        best_epoch_idx, best_epoch_score = max(epoch_scores, key=lambda x: x[1])
        best_epoch_item = None
        for e in epochs:
            if int(e['epoch']) == best_epoch_idx:
                best_epoch_item = e
                break

        if best_epoch_item is None:
            return None

        val_auroc_series = _extract_series(epochs, 'val_auroc')
        val_kappa_series = _extract_series(epochs, 'val_kappa')
        val_loss_series  = _extract_series(epochs, 'val_loss_epoch')

        auroc_global, auroc_recent = _compute_slopes(val_auroc_series, higher_is_better=True)
        kappa_global, kappa_recent = _compute_slopes(val_kappa_series, higher_is_better=True)
        loss_global, loss_recent   = _compute_slopes(val_loss_series, higher_is_better=False)

        trend_score = (
            0.35 * auroc_global +
            0.35 * auroc_recent +
            0.15 * kappa_global +
            0.15 * kappa_recent +
            0.25 * loss_global +
            0.25 * loss_recent
        )

        def _recent_variability(series):
            if len(series) < 3:
                return 0.0
            ys = np.array([p[1] for p in series], dtype=float)
            ys = _ema(ys, alpha=0.3)
            start = max(0, int(len(ys) * 0.7))
            recent = ys[start:]
            if len(recent) < 2:
                return 0.0
            return float(np.var(np.diff(recent)))

        auroc_var = _recent_variability(val_auroc_series)
        kappa_var = _recent_variability(val_kappa_series)
        loss_var = _recent_variability(val_loss_series)

        stability_penalty = 2.0 * auroc_var + 1.5 * kappa_var + 1.0 * loss_var

        run_score = best_epoch_score + 0.5 * trend_score - 0.35 * stability_penalty

        return {
            'best_epoch': best_epoch_idx,
            'best_epoch_score': float(best_epoch_score),
            'run_score': float(run_score),
            'trend_score': float(trend_score),
            'stability_penalty': float(stability_penalty),
            'best_epoch_metrics': dict(best_epoch_item.get('metrics', {})),
            'epoch_scores': epoch_scores,
            'n_epochs': len(epochs),
            'auroc_global_slope': float(auroc_global),
            'auroc_recent_slope': float(auroc_recent),
            'kappa_global_slope': float(kappa_global),
            'kappa_recent_slope': float(kappa_recent),
            'loss_global_slope': float(loss_global),
            'loss_recent_slope': float(loss_recent),
        }

    # Logic

    trains_root_dir = os.path.abspath(trains_root_dir)

    if not os.path.isdir(trains_root_dir):
        raise ValueError(f'Path does not exist: {trains_root_dir}')

    if k <= 0:
        k = 5

    candidates = []

    for train_name in sorted(os.listdir(trains_root_dir)):
        train_dir = os.path.join(trains_root_dir, train_name)
        if not os.path.isdir(train_dir):
            continue

        logs_dir = os.path.join(train_dir, 'logs')
        checkpoints_dir = os.path.join(train_dir, 'checkpoints')

        hparams_path = os.path.join(logs_dir, 'hparams.yaml')
        event_path = _resolve_event_file(logs_dir)
        checkpoint_info = _resolve_checkpoint(checkpoints_dir)
        checkpoint_path = checkpoint_info['selected']

        if not os.path.exists(hparams_path):
            continue
        if event_path is None:
            continue
        if checkpoint_path is None:
            continue

        try:
            hparams = parse_params(hparams_path)
            epochs = read_logs(event_path, epoch_tag=epoch_tag)

            if not epochs:
                continue

            run_info = _compute_run_score(epochs)
            if run_info is None:
                continue

            candidates.append({
                'train_dir': train_dir,
                'train_name': train_name,
                'logs_dir': logs_dir,
                'checkpoints_dir': checkpoints_dir,
                'event_path': event_path,
                'hparams_path': hparams_path,
                'checkpoint_path': checkpoint_path,
                'best_checkpoint_path': checkpoint_info['best'],
                'last_checkpoint_path': checkpoint_info['last'],
                'checkpoint_type': checkpoint_info.get('selected_type') or ('best' if checkpoint_path == checkpoint_info['best'] and checkpoint_info['best'] is not None else 'last'),
                'hparams': hparams,
                **run_info
            })

        except Exception as e:
            print(f'[WARN] Omite {train_dir}: {e}')
            continue

    candidates.sort(key=lambda x: x['run_score'], reverse=True)

    return candidates[:k]
