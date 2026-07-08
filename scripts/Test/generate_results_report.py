"""
Generate a Markdown report from a `Resultados/` folder.

Expected layout:

    Resultados/
        T1_InstanceMLP/
            Entrenamientos/
                train_optuna_trial_.../
                    logs/hparams.yaml
                    logs/events.out.tfevents...
                    vertex_metrics.json  (optional)
        T2_1_SInstanceMLP/
        T2_2_SInstanceMLP/

The script infers the observed search space from the hparams of all runs in
each experiment folder, ranks runs with a multi-metric composite score, and
then ranks model families using the average score of their top-k runs.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re
import struct

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


METRIC_PREFIXES = ("val_", "train_", "patch_", "vertex_")

DEFAULT_METRIC_WEIGHTS = {
    "val_auroc": 3.0,
    "val_f1": 2.5,
    "val_kappa": 2.0,
    "val_loss": 1.5,
    "val_recall": 1.0,
    "val_precision": 1.0,
    "val_accuracy": 1.0,
    "val_patch_auroc": 2.0,
    "val_patch_f1": 1.5,
    "val_patch_kappa": 1.5,
    "val_patch_mean_abs_error": 1.0,
    "val_patch_rmse": 1.0,
}

DISPLAY_METRICS = [
    "val_auroc",
    "val_f1",
    "val_kappa",
    "val_loss",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_patch_auroc",
    "val_patch_f1",
    "val_patch_kappa",
    "val_patch_mean_abs_error",
    "val_patch_rmse",
]


def metric_higher_is_better_name(metric_name: str) -> bool:
    name = metric_name.lower()
    if "loss" in name:
        return False
    if any(token in name for token in ("brier", "nll", "ece", "rmse", "mean_abs_error", "mae")):
        return False
    return True


HPARAM_EXCLUDE_RE = re.compile(
    r"(?:^|_)(?:dir|path|dataset|root|home|checkpoint|ckpt|log|file|folder)(?:_|$)",
    re.IGNORECASE,
)


@dataclass
class RunRecord:
    experiment_name: str
    experiment_code: str
    model_name: str
    experiment_dir: Path
    run_dir: Path
    logs_dir: Path
    hparams: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    score: float | None = None

    @property
    def run_name(self) -> str:
        return self.run_dir.name


@dataclass
class SearchSpaceSummary:
    varying_hparams: list[str]
    unique_values: dict[str, list[Any]]
    observed_combinations: int
    inferred_space_size: int
    coverage: float


def decode_varint(buffer: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = buffer[pos]
        value |= (byte & 0x7F) << shift
        pos += 1
        shift += 7
        if not (byte & 0x80):
            return value, pos


def parse_message(buffer: bytes, pos: int = 0) -> dict:
    data: dict[int, Any] = {}
    end = len(buffer)

    while pos < end:
        header, pos = decode_varint(buffer, pos)
        field_number = header >> 3
        wire_type = header & 0x7

        if wire_type == 0:
            value, pos = decode_varint(buffer, pos)
        elif wire_type == 2:
            len_val, pos = decode_varint(buffer, pos)
            value = buffer[pos:pos + len_val]
            pos += len_val
        elif wire_type == 5:
            value = struct.unpack("<i", buffer[pos:pos + 4])[0]
            pos += 4
        elif wire_type == 1:
            value = struct.unpack("<q", buffer[pos:pos + 8])[0]
            pos += 8
        else:
            break

        if field_number in data:
            if not isinstance(data[field_number], list):
                data[field_number] = [data[field_number]]
            data[field_number].append(value)
        else:
            data[field_number] = value

    return data


def parse_summary(summary_bytes: bytes) -> dict[str, float]:
    summaries = {}
    summary_data = parse_message(summary_bytes)
    if 1 not in summary_data:
        return summaries

    values = summary_data[1] if isinstance(summary_data[1], list) else [summary_data[1]]
    for value_bytes in values:
        value_data = parse_message(value_bytes)
        tag = None
        simple_value = None

        if 1 in value_data:
            tag = value_data[1].decode("utf-8", errors="ignore")
        if 2 in value_data:
            int_val = value_data[2]
            simple_value = struct.unpack("<f", struct.pack("<i", int_val))[0]

        if tag and simple_value is not None and tag.startswith(METRIC_PREFIXES):
            summaries[tag] = float(simple_value)

    return summaries


def parse_event_file_fast(event_path: Path) -> dict[str, float]:
    metrics = {}
    try:
        buffer = event_path.read_bytes()
    except OSError:
        return metrics

    pos = 0
    while pos < len(buffer):
        if pos + 8 > len(buffer):
            break
        length = int.from_bytes(buffer[pos:pos + 8], "little")
        pos += 8
        if pos + 4 > len(buffer):
            break
        pos += 4
        if pos + length > len(buffer):
            break

        data = buffer[pos:pos + length]
        pos += length
        if pos + 4 > len(buffer):
            break
        pos += 4

        try:
            event_data = parse_message(data)
            if 5 in event_data:
                for tag, value in parse_summary(event_data[5]).items():
                    if tag not in metrics:
                        metrics[tag] = value
                    elif metric_higher_is_better_name(tag):
                        metrics[tag] = max(metrics[tag], value)
                    else:
                        metrics[tag] = min(metrics[tag], value)
        except Exception:
            continue

    return metrics


def parse_event_dir_with_tensorboard(logs_dir: Path) -> dict[str, float]:
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return {}

    try:
        accumulator = EventAccumulator(str(logs_dir), size_guidance={"scalars": 0})
        accumulator.Reload()
    except Exception:
        return {}

    metrics = {}
    for tag in accumulator.Tags().get("scalars", []):
        if not tag.startswith(METRIC_PREFIXES):
            continue
        try:
            events = accumulator.Scalars(tag)
        except Exception:
            continue
        if events:
            if metric_higher_is_better_name(tag):
                selected = max(events, key=lambda event: event.value)
            else:
                selected = min(events, key=lambda event: event.value)
            metrics[tag] = float(selected.value)

    return metrics


def parse_event_dir(logs_dir: Path) -> dict[str, float]:
    metrics = parse_event_dir_with_tensorboard(logs_dir)
    if metrics:
        return metrics

    event_files = sorted(
        logs_dir.glob("events.out.tfevents*"),
        key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
    )
    for event_path in event_files:
        for tag, value in parse_event_file_fast(event_path).items():
            if tag not in metrics:
                metrics[tag] = value
            elif metric_higher_is_better_name(tag):
                metrics[tag] = max(metrics[tag], value)
            else:
                metrics[tag] = min(metrics[tag], value)
    return metrics


def try_parse_scalar(value_str: str) -> Any:
    s = value_str.strip()
    if s == "":
        return ""
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("none", "null", "~"):
        return None

    try:
        if s.startswith("0") and len(s) > 1 and not s.startswith(("0.", "0e", "0E")):
            raise ValueError
        return int(s)
    except Exception:
        pass

    try:
        return float(s)
    except Exception:
        pass

    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        try:
            return ast.literal_eval(s)
        except Exception:
            return s[1:-1]

    return s


def parse_list_value(value_str: str) -> Any:
    s = value_str.strip()
    if not s or s == "[]":
        return []

    if "\n" in s or re.search(r"(^|\s)-\s*", s):
        items = []
        for line in s.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("-"):
                items.append(try_parse_scalar(line[1:].strip()))
            else:
                items.append(try_parse_scalar(line))
        return items

    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            inner = s[1:-1].strip()
            return [try_parse_scalar(p.strip()) for p in inner.split(",") if p.strip()]

    return try_parse_scalar(s)


def normalize_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(normalize_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(normalize_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, normalize_value(v)) for k, v in value.items()))
    return value


def value_key(value: Any) -> str:
    value = normalize_value(value)
    if isinstance(value, tuple):
        return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)
    return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)


def read_hparams_fallback(params_path: Path) -> dict[str, Any]:
    hypers = {}
    current_key = None
    current_value_lines: list[str] = []

    with params_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.rstrip()
            if ":" in line and not line.strip().startswith("-"):
                if current_key:
                    value = "\n".join(current_value_lines).strip()
                    hypers[current_key] = normalize_value(parse_list_value(value))
                key, value_start = line.split(":", 1)
                current_key = key.strip()
                current_value_lines = [value_start.strip()]
            elif line.strip().startswith("-"):
                current_value_lines.append(line.strip())
            elif current_key:
                current_value_lines.append(line.strip())

    if current_key:
        value = "\n".join(current_value_lines).strip()
        hypers[current_key] = normalize_value(parse_list_value(value))

    return hypers


def read_hparams(params_path: Path) -> dict[str, Any]:
    try:
        import yaml

        with params_path.open("r", encoding="utf-8", errors="ignore") as f:
            parsed = yaml.safe_load(f)
        if isinstance(parsed, dict):
            return {str(k): normalize_value(v) for k, v in parsed.items()}
    except Exception:
        pass

    return read_hparams_fallback(params_path)


def load_vertex_metrics(run_dir: Path) -> dict[str, float]:
    vertex_path = run_dir / "vertex_metrics.json"
    if not vertex_path.is_file():
        return {}

    try:
        data = json.loads(vertex_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    metrics = {}
    selected = data.get("selected_metrics")
    if isinstance(selected, dict):
        for key, value in selected.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"val_patch_{key}"] = float(value)

    if isinstance(data.get("selected_threshold"), (int, float)):
        metrics["val_patch_selected_threshold"] = float(data["selected_threshold"])

    return metrics


def infer_experiment_identity(experiment_name: str) -> tuple[str, str]:
    match = re.match(r"^(T\d+(?:_\d+)*)_(.+)$", experiment_name)
    if match:
        return match.group(1), match.group(2)

    parts = experiment_name.split("_", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return experiment_name, experiment_name


def find_hparams_files(experiment_dir: Path) -> list[Path]:
    train_dir = experiment_dir / "Entrenamientos"
    if not train_dir.is_dir():
        return []
    return sorted(train_dir.glob("**/hparams.yaml"))


def collect_runs(results_dir: Path) -> list[RunRecord]:
    runs = []
    for experiment_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        hparams_files = find_hparams_files(experiment_dir)
        if not hparams_files:
            continue

        experiment_code, model_name = infer_experiment_identity(experiment_dir.name)

        for hparams_path in hparams_files:
            logs_dir = hparams_path.parent
            run_dir = logs_dir.parent if logs_dir.name.lower() == "logs" else logs_dir

            hparams = read_hparams(hparams_path)
            metrics = parse_event_dir(logs_dir)
            metrics.update(load_vertex_metrics(run_dir))

            runs.append(
                RunRecord(
                    experiment_name=experiment_dir.name,
                    experiment_code=experiment_code,
                    model_name=model_name,
                    experiment_dir=experiment_dir,
                    run_dir=run_dir,
                    logs_dir=logs_dir,
                    hparams=hparams,
                    metrics=metrics,
                )
            )

    return runs


def parse_metric_weights(items: list[str]) -> dict[str, float]:
    if not items:
        return dict(DEFAULT_METRIC_WEIGHTS)

    weights = {}
    for item in items:
        if "=" in item:
            name, raw_weight = item.split("=", 1)
            weights[name.strip()] = float(raw_weight.strip())
        else:
            weights[item.strip()] = 1.0
    return weights


def metric_higher_is_better(metric_name: str) -> bool:
    return metric_higher_is_better_name(metric_name)


def numeric_metric(record: RunRecord, metric: str) -> float | None:
    value = record.metrics.get(metric)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def assign_composite_scores(records: list[RunRecord], metric_weights: dict[str, float]) -> None:
    if not records:
        return

    normalized_by_metric: dict[str, dict[int, float]] = {}

    for metric in metric_weights:
        values = []
        for idx, record in enumerate(records):
            value = numeric_metric(record, metric)
            if value is not None:
                values.append((idx, value))

        if not values:
            continue

        raw_values = [v for _, v in values]
        vmin = min(raw_values)
        vmax = max(raw_values)

        metric_norm = {}
        for idx, value in values:
            if math.isclose(vmin, vmax):
                norm = 0.5
            else:
                norm = (value - vmin) / (vmax - vmin)
                if not metric_higher_is_better(metric):
                    norm = 1.0 - norm
            metric_norm[idx] = float(norm)

        normalized_by_metric[metric] = metric_norm

    for idx, record in enumerate(records):
        weighted_sum = 0.0
        used_weight = 0.0
        for metric, weight in metric_weights.items():
            norm = normalized_by_metric.get(metric, {}).get(idx)
            if norm is None:
                continue
            weighted_sum += weight * norm
            used_weight += abs(weight)
        record.score = weighted_sum / used_weight if used_weight > 0 else None


def hparam_is_reportable(name: str) -> bool:
    if HPARAM_EXCLUDE_RE.search(name):
        return False
    return True


def summarize_search_space(records: list[RunRecord]) -> SearchSpaceSummary:
    hparam_names = sorted({
        name
        for record in records
        for name in record.hparams
        if hparam_is_reportable(name)
    })

    unique_values: dict[str, list[Any]] = {}
    varying_hparams = []

    for name in hparam_names:
        by_key = {}
        for record in records:
            if name in record.hparams:
                value = normalize_value(record.hparams[name])
                by_key[value_key(value)] = value
        values = list(by_key.values())
        if len(values) > 1:
            values.sort(key=lambda v: format_value(v))
            unique_values[name] = values
            varying_hparams.append(name)

    inferred_space_size = 1
    for name in varying_hparams:
        inferred_space_size *= max(1, len(unique_values[name]))

    combos = set()
    for record in records:
        combo = tuple((name, value_key(record.hparams.get(name, "<missing>"))) for name in varying_hparams)
        combos.add(combo)

    observed_combinations = len(combos) if varying_hparams else min(1, len(records))
    coverage = 1.0 if inferred_space_size <= 1 else min(1.0, observed_combinations / inferred_space_size)

    return SearchSpaceSummary(
        varying_hparams=varying_hparams,
        unique_values=unique_values,
        observed_combinations=observed_combinations,
        inferred_space_size=inferred_space_size,
        coverage=coverage,
    )


def format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    if not math.isfinite(float(value)):
        return "-"
    value = float(value)
    if abs(value) >= 1000 or (0 < abs(value) < 0.001):
        return f"{value:.{digits}e}"
    return f"{value:.{digits}f}"


def format_int(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value:.3e}"
    return f"{value:,}".replace(",", ".")


def format_percent(value: float) -> str:
    if value <= 0:
        return "0%"
    if value < 0.001:
        return f"{value * 100:.4f}%"
    if value < 0.01:
        return f"{value * 100:.3f}%"
    return f"{value * 100:.2f}%"


def format_value(value: Any) -> str:
    value = normalize_value(value)
    if value is None:
        return "None"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return format_float(value, digits=5)
    if isinstance(value, tuple):
        if value and all(isinstance(item, tuple) and len(item) == 2 for item in value):
            return "{" + ", ".join(f"{k}: {format_value(v)}" for k, v in value) + "}"
        return "[" + ", ".join(format_value(v) for v in value) + "]"
    return str(value)


def format_value_set(values: list[Any], max_values: int) -> str:
    if len(values) <= max_values:
        return ", ".join(format_value(v) for v in values)

    numeric_values = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(numeric_values) == len(values):
        vmin = min(float(v) for v in numeric_values)
        vmax = max(float(v) for v in numeric_values)
        return f"rango {format_float(vmin, 5)} - {format_float(vmax, 5)} ({len(values)} valores observados)"

    preview = ", ".join(format_value(v) for v in values[:max_values])
    return f"{preview}, ... ({len(values)} valores observados)"


def markdown_escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", "<br>")


def metrics_cell(record: RunRecord, metrics: list[str] | None = None, max_metrics: int = 6) -> str:
    metrics = metrics or DISPLAY_METRICS
    parts = []
    for metric in metrics:
        value = numeric_metric(record, metric)
        if value is not None:
            parts.append(f"{metric}={format_float(value)}")
        if len(parts) >= max_metrics:
            break
    return "<br>".join(parts) if parts else "-"


def hparams_cell(record: RunRecord, hparam_names: list[str], max_items: int = 10) -> str:
    parts = []
    for name in hparam_names:
        if name in record.hparams:
            parts.append(f"{name}={format_value(record.hparams[name])}")
        if len(parts) >= max_items:
            break

    if not parts:
        return "-"
    if len(hparam_names) > max_items:
        parts.append(f"... +{len(hparam_names) - max_items}")
    return "<br>".join(parts)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_Sin datos._\n"

    out = []
    out.append("| " + " | ".join(markdown_escape(h) for h in headers) + " |")
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(markdown_escape(cell) for cell in row) + " |")
    return "\n".join(out) + "\n"


def reliability_label(run_count: int, scored_count: int, coverage: float) -> tuple[str, str]:
    if scored_count == 0:
        return "baja", "no hay metricas suficientes para comparar runs"

    if run_count >= 80:
        label = "alta"
        reason = "hay muchos entrenamientos para un TFG (>=80)"
    elif run_count >= 25:
        label = "media"
        reason = "hay una muestra razonable de entrenamientos (25-79)"
    else:
        label = "baja"
        reason = "hay pocos entrenamientos (<25)"

    if coverage >= 0.50 and run_count >= 10 and label != "alta":
        label = "alta" if label == "media" else "media"
        reason += " y la malla inferida esta bastante cubierta"
    elif coverage < 0.02 and run_count < 40 and label == "media":
        label = "baja"
        reason += ", pero la cobertura de la malla inferida es muy baja"

    return label, reason


def group_by_experiment(records: list[RunRecord]) -> dict[str, list[RunRecord]]:
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.experiment_name, []).append(record)
    return dict(sorted(grouped.items()))


def group_by_model(records: list[RunRecord]) -> dict[str, list[RunRecord]]:
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.model_name, []).append(record)
    return dict(sorted(grouped.items()))


def sorted_scored(records: list[RunRecord], reverse: bool = True) -> list[RunRecord]:
    return sorted(
        [record for record in records if record.score is not None],
        key=lambda record: record.score if record.score is not None else float("-inf"),
        reverse=reverse,
    )


def build_run_rows(records: list[RunRecord], hparam_names: list[str], top_k: int) -> list[list[Any]]:
    rows = []
    for idx, record in enumerate(records[:top_k], start=1):
        rows.append([
            idx,
            record.run_name,
            format_float(record.score),
            metrics_cell(record),
            hparams_cell(record, hparam_names),
        ])
    return rows


def build_model_ranking(records: list[RunRecord], top_k: int) -> list[dict[str, Any]]:
    ranking = []
    for model_name, model_records in group_by_model(records).items():
        scored = sorted_scored(model_records, reverse=True)
        if not scored:
            continue

        top_records = scored[:top_k]
        mean_top = sum(r.score for r in top_records if r.score is not None) / len(top_records)
        experiments = sorted({r.experiment_name for r in model_records})

        ranking.append({
            "model_name": model_name,
            "mean_top_score": mean_top,
            "best_score": top_records[0].score,
            "n_runs": len(model_records),
            "n_scored": len(scored),
            "n_experiments": len(experiments),
            "best_experiment": top_records[0].experiment_name,
            "best_run": top_records[0],
            "top_records": top_records,
        })

    ranking.sort(key=lambda item: item["mean_top_score"], reverse=True)
    return ranking


def write_experiment_section(
    lines: list[str],
    experiment_name: str,
    records: list[RunRecord],
    top_k: int,
    max_values: int,
) -> None:
    first = records[0]
    search = summarize_search_space(records)
    scored = sorted_scored(records, reverse=True)
    worst = sorted_scored(records, reverse=False)
    reliability, reason = reliability_label(len(records), len(scored), search.coverage)

    lines.append(f"### Experimento {experiment_name}")
    lines.append("")
    lines.append(f"- Codigo: `{first.experiment_code}`")
    lines.append(f"- Modelo: `{first.model_name}`")
    lines.append(f"- Runs encontrados: **{len(records)}**; runs con score: **{len(scored)}**")
    lines.append(
        "- Espacio inferido: "
        f"**{format_int(search.inferred_space_size)}** combinaciones observadas posibles; "
        f"**{format_int(search.observed_combinations)}** combinaciones entrenadas; "
        f"cobertura aproximada **{format_percent(search.coverage)}**"
    )
    lines.append(f"- Fiabilidad: **{reliability}** ({reason}).")
    lines.append("")

    lines.append("#### Espacio de busqueda observado")
    lines.append("")
    if not search.varying_hparams:
        lines.append("_No se detectaron hiperparametros variables en los hparams de este experimento._")
        lines.append("")
    else:
        rows = []
        for name in search.varying_hparams:
            values = search.unique_values[name]
            rows.append([name, len(values), format_value_set(values, max_values=max_values)])
        lines.append(markdown_table(["Hiperparametro", "Valores", "Valores probados"], rows))
        lines.append("")

    lines.append(f"#### Top {top_k} mejores runs")
    lines.append("")
    lines.append(markdown_table(
        ["#", "Run", "Score", "Metricas", "Hiperparametros variables"],
        build_run_rows(scored, search.varying_hparams, top_k),
    ))
    lines.append("")

    lines.append(f"#### Top {top_k} peores runs")
    lines.append("")
    lines.append(markdown_table(
        ["#", "Run", "Score", "Metricas", "Hiperparametros variables"],
        build_run_rows(worst, search.varying_hparams, top_k),
    ))
    lines.append("")


def generate_report(
    results_dir: Path,
    output_path: Path,
    metric_weights: dict[str, float],
    top_k: int,
    model_top_k: int,
    max_values: int,
) -> None:
    records = collect_runs(results_dir)
    assign_composite_scores(records, metric_weights)

    lines = []
    lines.append("# Reporte de resultados")
    lines.append("")
    lines.append(f"- Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- Carpeta analizada: `{results_dir}`")
    lines.append(f"- Runs encontrados: **{len(records)}**")
    lines.append("")
    lines.append("## Score compuesto")
    lines.append("")
    lines.append(
        "El ranking usa normalizacion min-max por metrica. Las metricas tipo loss, "
        "Brier, NLL, ECE, RMSE o error absoluto se minimizan; el resto se maximiza. "
        "Si un run no tiene una metrica, esa metrica no cuenta para su media ponderada."
    )
    lines.append("")
    lines.append(markdown_table(
        ["Metrica", "Peso", "Objetivo"],
        [
            [metric, weight, "max" if metric_higher_is_better(metric) else "min"]
            for metric, weight in metric_weights.items()
        ],
    ))
    lines.append("")

    if not records:
        lines.append("_No se encontraron runs con `logs/hparams.yaml` bajo la estructura esperada._")
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return

    model_ranking = build_model_ranking(records, top_k=model_top_k)

    lines.append("## Ranking global de modelos")
    lines.append("")
    lines.append(
        f"Cada modelo se puntua con la media de sus mejores {model_top_k} runs "
        "segun el score compuesto global."
    )
    lines.append("")

    model_rows = []
    for idx, item in enumerate(model_ranking, start=1):
        best_run: RunRecord = item["best_run"]
        model_rows.append([
            idx,
            item["model_name"],
            format_float(item["mean_top_score"]),
            format_float(item["best_score"]),
            item["n_runs"],
            item["n_experiments"],
            item["best_experiment"],
            best_run.run_name,
            metrics_cell(best_run),
        ])

    lines.append(markdown_table(
        ["#", "Modelo", f"Media top{model_top_k}", "Mejor score", "Runs", "Experimentos", "Mejor experimento", "Mejor run", "Metricas mejor run"],
        model_rows,
    ))
    lines.append("")

    lines.append("## Detalle por modelo y experimento")
    lines.append("")

    for model_name, model_records in group_by_model(records).items():
        lines.append(f"## Modelo {model_name}")
        lines.append("")

        experiments = group_by_experiment(model_records)
        for experiment_name, experiment_records in experiments.items():
            write_experiment_section(
                lines=lines,
                experiment_name=experiment_name,
                records=experiment_records,
                top_k=top_k,
                max_values=max_values,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown report for a Resultados/ experiment folder."
    )
    parser.add_argument(
        "results_dir",
        type=Path,
        help="Path to the Resultados folder containing T*_ModelName experiment folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output Markdown path. Defaults to <results_dir>/reporte_resultados.md.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of best/worst runs shown per experiment.",
    )
    parser.add_argument(
        "--model-top-k",
        type=int,
        default=3,
        help="Number of best runs used to rank each model family.",
    )
    parser.add_argument(
        "--metric-weights",
        nargs="*",
        default=[],
        help="Metric weights as name=value. Example: val_auroc=3 val_f1=2 val_kappa=2 val_loss=1",
    )
    parser.add_argument(
        "--max-values",
        type=int,
        default=12,
        help="Maximum number of explicit hparam values before printing a range/summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir.resolve()
    output_path = args.output.resolve() if args.output else results_dir / "reporte_resultados.md"

    if not results_dir.is_dir():
        raise NotADirectoryError(f"Resultados folder not found: {results_dir}")

    metric_weights = parse_metric_weights(args.metric_weights)
    generate_report(
        results_dir=results_dir,
        output_path=output_path,
        metric_weights=metric_weights,
        top_k=args.top_k,
        model_top_k=args.model_top_k,
        max_values=args.max_values,
    )
    print(f"[REPORT] Saved {output_path}")


if __name__ == "__main__":
    main()
