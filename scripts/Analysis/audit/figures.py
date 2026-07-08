"""
Figures: generates SVG figures for the audit report.

Uses matplotlib with SVG backend. All figures are single-panel or use
hue-based grouping to avoid generating duplicate charts.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Suppress matplotlib font warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
import matplotlib
matplotlib.use("SVG")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
}

matplotlib.rcParams.update(STYLE)

COLORS = {
    "positive": "#2196F3",  # Blue
    "negative": "#FF9800",  # Orange
    "train": "#4CAF50",     # Green
    "val": "#2196F3",       # Blue
    "test": "#F44336",      # Red
    "unknown": "#9E9E9E",   # Grey
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fig_path(output_dir: str, name: str) -> str:
    return os.path.join(output_dir, name)


def _save_close(fig, path: str):
    """Save figure as SVG and close."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def _extract_values(rows: List[Dict], col: str, label_filter: Optional[str] = None,
                    split_filter: Optional[str] = None) -> np.ndarray:
    """Extract numeric values for a column, optionally filtered."""
    vals = []
    for r in rows:
        if label_filter and r.get("label") != label_filter:
            continue
        if split_filter and r.get("split") != split_filter:
            continue
        v = r.get(col)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    return np.array(vals, dtype=np.float64)


def _has_metric(rows: List[Dict], col: str) -> bool:
    for r in rows:
        v = r.get(col)
        try:
            if v is not None and np.isfinite(v):
                return True
        except TypeError:
            continue
    return False


def _boxplot_data(rows: List[Dict], col: str, group_by: str = "label",
                  groups: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """Group values for boxplot."""
    if groups is None:
        if group_by == "label":
            groups = ["positive", "negative"]
        elif group_by == "split":
            groups = ["train", "val", "test"]

    result = {}
    for g in groups:
        if group_by == "label":
            vals = _extract_values(rows, col, label_filter=g)
        elif group_by == "split":
            vals = _extract_values(rows, col, split_filter=g)
        else:
            vals = np.array([])
        if len(vals) > 0:
            result[g] = vals
    return result


def _stats_table(values: np.ndarray) -> Dict[str, Any]:
    """Compute compact stats table."""
    if len(values) == 0:
        return {"n": 0}
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    iqr = q75 - q25
    n_out, _ = _iqr_outlier_count(values, iqr, q25, q75)
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "IQR": float(iqr),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "n_outliers": n_out,
    }


def _iqr_outlier_count(values: np.ndarray, iqr: float, q25: float, q75: float) -> Tuple[int, float]:
    if iqr <= 0:
        return 0, 0.0
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    n = int(np.sum((values < lower) | (values > upper)))
    return n, float(n / len(values))


# ---------------------------------------------------------------------------
# Individual figure functions
# ---------------------------------------------------------------------------

def fig_dataset_composition(rows: List[Dict], output_dir: str):
    """A. Dataset composition by split and label."""
    fig, ax = plt.subplots(figsize=(8, 5))

    splits = ["train", "val", "test", "unknown"]
    labels = ["positive", "negative"]
    data = {}
    for sp in splits:
        data[sp] = {}
        for lb in labels:
            data[sp][lb] = sum(1 for r in rows if r.get("split") == sp and r.get("label") == lb)

    x = np.arange(len(splits))
    width = 0.35
    bars_pos = [data[sp]["positive"] for sp in splits]
    bars_neg = [data[sp]["negative"] for sp in splits]

    ax.bar(x - width/2, bars_pos, width, label="Positive", color=COLORS["positive"], alpha=0.85)
    ax.bar(x + width/2, bars_neg, width, label="Negative", color=COLORS["negative"], alpha=0.85)

    ax.set_ylabel("Nº de proteínas")
    ax.set_title("Composición del dataset por split y etiqueta")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend()

    _save_close(fig, _fig_path(output_dir, "dataset_composition_by_split_label.svg"))


def fig_boxplot_by_label(
    rows: List[Dict], col: str, output_dir: str, filename: str,
    title: Optional[str] = None, ylabel: Optional[str] = None,
):
    """Generic boxplot comparing positive vs negative for a metric."""
    data = _boxplot_data(rows, col, group_by="label")
    if not data:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    positions = []
    labels = []
    all_vals = []

    for i, (group, vals) in enumerate(data.items()):
        positions.append(i)
        labels.append(group.capitalize())
        all_vals.append(vals)

    bp = ax.boxplot(all_vals, positions=positions, widths=0.5,
                     patch_artist=True, showfliers=True, flierprops={"marker": ".", "alpha": 0.4})

    for i, (group, _) in enumerate(data.items()):
        color = COLORS.get(group, "#888888")
        bp['boxes'][i].set_facecolor(color)
        bp['boxes'][i].set_alpha(0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_title(title or col.replace("_", " ").title())
    ax.set_ylabel(ylabel or "")

    # Add stats as text
    stats_text = ""
    for group, vals in data.items():
        s = _stats_table(vals)
        stats_text += f"{group}: n={s['n']}, med={s['median']:.3f}, IQR={s['IQR']:.3f}\n"

    _save_close(fig, _fig_path(output_dir, filename))

    return stats_text


def fig_boxplot_by_split(
    rows: List[Dict], col: str, output_dir: str, filename: str,
    label_filter: str = "positive",
    title: Optional[str] = None, ylabel: Optional[str] = None,
):
    """Boxplot for a metric across splits (for positives only typically)."""
    data = _boxplot_data(rows, col, group_by="split")
    ordered = {}
    for sp in ["train", "val", "test"]:
        if sp in data:
            ordered[sp] = data[sp]
    if not ordered:
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    positions = list(range(len(ordered)))
    all_vals = list(ordered.values())

    bp = ax.boxplot(all_vals, positions=positions, widths=0.5,
                     patch_artist=True, showfliers=True, flierprops={"marker": ".", "alpha": 0.4})

    for i, (group, _) in enumerate(ordered.items()):
        color = COLORS.get(group, "#888888")
        bp['boxes'][i].set_facecolor(color)
        bp['boxes'][i].set_alpha(0.6)

    ax.set_xticks(positions)
    ax.set_xticklabels(list(ordered.keys()))
    ax.set_title(title or f"{col.replace('_', ' ').title()} ({label_filter})")
    ax.set_ylabel(ylabel or "")

    _save_close(fig, _fig_path(output_dir, filename))


def fig_scatter(
    rows: List[Dict], col_x: str, col_y: str,
    output_dir: str, filename: str,
    title: Optional[str] = None,
    xlabel: Optional[str] = None, ylabel: Optional[str] = None,
    color_by: str = "label",
):
    """Scatter plot of two metrics, colored by label or split."""
    fig, ax = plt.subplots(figsize=(7, 5))

    groups = set(r.get(color_by, "unknown") for r in rows)
    for group in sorted(groups):
        vals_x = []
        vals_y = []
        for r in rows:
            if r.get(color_by) == group:
                vx = r.get(col_x)
                vy = r.get(col_y)
                if vx is not None and vy is not None and np.isfinite(vx) and np.isfinite(vy):
                    vals_x.append(float(vx))
                    vals_y.append(float(vy))
        if vals_x:
            ax.scatter(vals_x, vals_y, label=str(group).capitalize(),
                       color=COLORS.get(group, "#888888"),
                       alpha=0.6, s=20, edgecolors="none")

    ax.set_xlabel(xlabel or col_x.replace("_", " ").title())
    ax.set_ylabel(ylabel or col_y.replace("_", " ").title())
    ax.set_title(title or f"{col_y.replace('_', ' ').title()} vs {col_x.replace('_', ' ').title()}")
    ax.legend()

    _save_close(fig, _fig_path(output_dir, filename))


def fig_boxplot_by_label_and_split(
    rows: List[Dict], col: str, output_dir: str, filename: str,
    title: Optional[str] = None, ylabel: Optional[str] = None,
    splits: Optional[List[str]] = None,
    labels: Optional[List[str]] = None,
    label_filter: Optional[str] = None,
):
    """
    Boxplot with one box per (split × label) combination.

    Produces up to 6 boxes: train_pos, train_neg, val_pos, val_neg, test_pos, test_neg.
    If label_filter is given, only that label is shown (e.g. 'positive' for MIL signal plots).
    """
    if splits is None:
        splits = ["train", "val", "test"]
    if labels is None:
        labels = [label_filter] if label_filter else ["positive", "negative"]

    groups: List[Tuple[str, str]] = [(sp, lb) for sp in splits for lb in labels]
    group_vals: Dict[Tuple[str, str], np.ndarray] = {}
    for sp, lb in groups:
        vals = _extract_values(rows, col, label_filter=lb, split_filter=sp)
        if len(vals) > 0:
            group_vals[(sp, lb)] = vals

    if not group_vals:
        return

    available = [(sp, lb) for sp, lb in groups if (sp, lb) in group_vals]
    n_boxes = len(available)

    fig_w = max(7, n_boxes * 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, 5))

    positions = list(range(n_boxes))
    all_vals = [group_vals[key] for key in available]
    x_labels = [f"{sp}\n{lb[:3].capitalize()}" for sp, lb in available]
    patch_colors = [COLORS.get(lb, "#888888") for _, lb in available]

    bp = ax.boxplot(all_vals, positions=positions, widths=0.5,
                    patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "alpha": 0.4, "markersize": 4})

    for patch, color in zip(bp["boxes"], patch_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    for whisker in bp["whiskers"]:
        whisker.set_color("#555555")
    for cap in bp["caps"]:
        cap.set_color("#555555")
    for median in bp["medians"]:
        median.set_color("#333333")
        median.set_linewidth(1.8)

    # Sample-size annotation below each box
    for pos, (sp, lb) in zip(positions, available):
        n = len(group_vals[(sp, lb)])
        ax.text(pos, ax.get_ylim()[0], f"n={n}", ha="center", va="top",
                fontsize=6.5, color="#555555")

    ax.set_xticks(positions)
    ax.set_xticklabels(x_labels, fontsize=8)
    ax.set_title(title or col.replace("_", " ").title())
    ax.set_ylabel(ylabel or "")

    if not label_filter:
        from matplotlib.patches import Patch as _Patch
        legend_elements = [
            _Patch(facecolor=COLORS["positive"], alpha=0.6, label="Positive"),
            _Patch(facecolor=COLORS["negative"], alpha=0.6, label="Negative"),
        ]
        ax.legend(handles=legend_elements, fontsize=8, loc="upper right")

    _save_close(fig, _fig_path(output_dir, filename))


def fig_correlation_heatmap(
    rows: List[Dict], columns: List[str],
    output_dir: str, filename: str,
    title: str = "Correlation Heatmap",
):
    """Correlation heatmap for selected metrics."""
    # Build matrix
    n = len(columns)
    if n < 2 or n > 50:
        return

    matrix = np.zeros((n, n))
    for i, col_i in enumerate(columns):
        vals_i = np.array([r.get(col_i) for r in rows if r.get(col_i) is not None and np.isfinite(r[col_i])],
                          dtype=np.float64)
        for j, col_j in enumerate(columns):
            vals_j = np.array([r.get(col_j) for r in rows if r.get(col_j) is not None and np.isfinite(r[col_j])],
                              dtype=np.float64)
            # Use intersection
            ids_i = set(i for i, r in enumerate(rows) if r.get(col_i) is not None and np.isfinite(r[col_i]))
            ids_j = set(i for i, r in enumerate(rows) if r.get(col_j) is not None and np.isfinite(r[col_j]))
            common = sorted(ids_i & ids_j)
            if len(common) < 3:
                matrix[i, j] = 0
                continue
            vi = np.array([float(rows[idx][col_i]) for idx in common])
            vj = np.array([float(rows[idx][col_j]) for idx in common])
            if np.std(vi) < 1e-12 or np.std(vj) < 1e-12:
                matrix[i, j] = 0
                continue
            corr = np.corrcoef(vi, vj)[0, 1]
            matrix[i, j] = corr if np.isfinite(corr) else 0

    fig, ax = plt.subplots(figsize=(max(10, n * 0.4), max(8, n * 0.35)))

    # Shorten labels
    short_labels = [c.replace("mean_", "").replace("median_", "").replace("_", "\n")[:20] for c in columns]
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels(short_labels, fontsize=6)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, shrink=0.8)

    _save_close(fig, _fig_path(output_dir, filename))


def fig_feature_distribution(
    rows: List[Dict], feat_name: str,
    output_dir: str, filename: str,
):
    """Distribution (histogram/KDE) of a feature mean by label."""
    pos_vals = _extract_values(rows, f"mean_{feat_name}", label_filter="positive")
    neg_vals = _extract_values(rows, f"mean_{feat_name}", label_filter="negative")

    if len(pos_vals) == 0 and len(neg_vals) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, 4))

    bins = 30
    alpha = 0.5
    if len(pos_vals) > 0:
        ax.hist(pos_vals, bins=bins, alpha=alpha, color=COLORS["positive"],
                label=f"Positive (n={len(pos_vals)})", density=True)
    if len(neg_vals) > 0:
        ax.hist(neg_vals, bins=bins, alpha=alpha, color=COLORS["negative"],
                label=f"Negative (n={len(neg_vals)})", density=True)

    ax.set_xlabel(feat_name.replace("_", " ").title())
    ax.set_ylabel("Densidad")
    ax.set_title(f"Distribución de {feat_name.replace('_', ' ').title()} media por proteína")
    ax.legend()

    _save_close(fig, _fig_path(output_dir, filename))


def fig_score_vs_metric(
    rows: List[Dict], metric_col: str, score_col: str,
    output_dir: str, filename: str,
    title: Optional[str] = None,
):
    """Model score vs a metric, colored by label."""
    # This is used for stratified evaluation; here rows must have score columns
    fig, ax = plt.subplots(figsize=(7, 5))

    for label, color in [("positive", COLORS["positive"]), ("negative", COLORS["negative"])]:
        xs, ys = [], []
        for r in rows:
            if r.get("label") != label:
                continue
            x = r.get(metric_col)
            y = r.get(score_col)
            if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
                xs.append(float(x))
                ys.append(float(y))
        if xs:
            ax.scatter(xs, ys, label=label.capitalize(), color=color, alpha=0.6, s=20)

    ax.set_xlabel(metric_col.replace("_", " ").title())
    ax.set_ylabel(score_col.replace("_", " ").title())
    ax.set_title(title or f"{score_col} vs {metric_col}")
    ax.legend()

    _save_close(fig, _fig_path(output_dir, filename))


# ---------------------------------------------------------------------------
# Master figure generator
# ---------------------------------------------------------------------------

def generate_all_figures(
    rows: List[Dict],
    output_dir: str,
    available_features: Optional[List[str]] = None,
    max_feature_figs: int = 10,
) -> List[Dict[str, str]]:
    """
    Generate all audit figures.

    Returns list of {"filename": str, "title": str, "description": str, "stats": str}.
    """
    figs_dir = os.path.join(output_dir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    figures_meta: List[Dict[str, str]] = []

    def _add(name, title, desc, stats=""):
        figures_meta.append({
            "filename": name,
            "title": title,
            "description": desc,
            "stats": stats,
        })

    # Determine which features are available
    if available_features is None:
        available_features = []
        for base in ["shape_index", "ddc", "hbond", "charge", "hphob"]:
            if _has_metric(rows, f"mean_{base}"):
                available_features.append(base)

    # A. Composition
    try:
        fig_dataset_composition(rows, figs_dir)
        _add("dataset_composition_by_split_label.svg",
             "Composición del dataset",
             "Distribución de proteínas positivas y negativas en cada split (train/val/test).")
    except Exception as e:
        print(f"[FIGURES][WARN] dataset_composition: {e}")

    # B. Size
    for col, fname, title in [
        ("n_vertices_mesh", "n_vertices_mesh_by_label.svg", "N vertices de malla por etiqueta"),
        ("n_faces_mesh", "n_faces_mesh_by_label.svg", "N caras de malla por etiqueta"),
        ("mesh_surface_area", "mesh_surface_area_by_label.svg", "Area de malla por etiqueta"),
        ("mesh_volume", "mesh_volume_by_label.svg", "Volumen de malla por etiqueta"),
        ("bbox_diagonal", "bbox_diagonal_by_label.svg", "Diagonal de caja envolvente por etiqueta"),
        ("bbox_volume", "bbox_volume_by_label.svg", "Volumen de caja envolvente por etiqueta"),
        ("centroid_radius_mean", "centroid_radius_mean_by_label.svg", "Radio medio al centroide por etiqueta"),
        ("centroid_radius_max", "centroid_radius_max_by_label.svg", "Radio maximo al centroide por etiqueta"),
        ("radius_gyration", "radius_gyration_by_label.svg", "Radio de giro por etiqueta"),
        ("n_vertices", "n_vertices_by_label.svg", "Nº de vértices por etiqueta"),
        ("n_residues", "n_residues_by_label.svg", "Nº de residuos por etiqueta"),
        ("n_chains", "n_chains_by_label.svg", "Nº de cadenas por etiqueta"),
        ("surface_area", "surface_area_by_label.svg", "Área superficial por etiqueta"),
    ]:
        try:
            if _has_metric(rows, col):
                stats = fig_boxplot_by_label(rows, col, figs_dir, fname, title=title,
                                              ylabel=col.replace("_", " ").title())
                _add(fname, title,
                     f"Boxplot comparando {col.replace('_', ' ')} entre proteínas positivas y negativas.",
                     stats or "")
        except Exception as e:
            print(f"[FIGURES][WARN] {fname}: {e}")

    # n_vertices vs surface_area scatter
    if _has_metric(rows, "n_vertices") and _has_metric(rows, "surface_area"):
        try:
            fig_scatter(rows, "surface_area", "n_vertices", figs_dir,
                        "n_vertices_vs_surface_area.svg",
                        title="Nº de vértices vs área superficial",
                        xlabel="Área superficial", ylabel="Nº de vértices")
            _add("n_vertices_vs_surface_area.svg",
                 "Vértices vs área superficial",
                 "Relación entre el número de vértices y el área superficial. Ambas son medidas de tamaño.")
        except Exception as e:
            print(f"[FIGURES][WARN] n_vertices_vs_surface_area: {e}")

    for x_col, y_col, fname, title in [
        ("bbox_diagonal", "mesh_surface_area", "surface_area_vs_bbox_diagonal.svg",
         "Area superficial vs diagonal de caja"),
        ("bbox_volume", "mesh_volume", "mesh_volume_vs_bbox_volume.svg",
         "Volumen de malla vs volumen de caja"),
        ("bbox_diagonal", "mean_concavity", "mean_concavity_vs_bbox_diagonal.svg",
         "Concavidad media vs tamano"),
    ]:
        if _has_metric(rows, x_col) and _has_metric(rows, y_col):
            try:
                fig_scatter(rows, x_col, y_col, figs_dir, fname,
                            title=title,
                            xlabel=x_col.replace("_", " ").title(),
                            ylabel=y_col.replace("_", " ").title())
                _add(fname, title,
                     f"Relacion entre {x_col.replace('_', ' ')} y {y_col.replace('_', ' ')} por etiqueta.")
            except Exception as e:
                print(f"[FIGURES][WARN] {fname}: {e}")

    for col, fname, title in [
        ("bbox_aspect_ratio", "bbox_aspect_ratio_by_label.svg", "Relacion de aspecto de caja por etiqueta"),
        ("surface_to_volume_ratio", "surface_to_volume_ratio_by_label.svg", "Superficie / volumen por etiqueta"),
        ("compactness_area_volume", "compactness_area_volume_by_label.svg", "Compactacion area-volumen por etiqueta"),
        ("sphericity", "sphericity_by_label.svg", "Esfericidad aproximada por etiqueta"),
        ("face_area_cv", "face_area_cv_by_label.svg", "Variacion de area de caras por etiqueta"),
    ]:
        try:
            if _has_metric(rows, col):
                stats = fig_boxplot_by_label(rows, col, figs_dir, fname, title=title)
                _add(fname, title,
                     f"Boxplot de {col.replace('_', ' ')} entre proteinas positivas y negativas.",
                     stats or "")
        except Exception as e:
            print(f"[FIGURES][WARN] {fname}: {e}")

    # C. Patches
    for col, fname, title in [
        ("patches_per_vertex", "patches_per_vertex_by_label.svg", "Parches por vertice"),
        ("mean_patch_fraction_vertices", "mean_patch_fraction_vertices_by_label.svg",
         "Fraccion media de superficie por parche"),
        ("max_patch_fraction_vertices", "max_patch_fraction_vertices_by_label.svg",
         "Fraccion maxima de superficie por parche"),
        ("mean_patch_size", "mean_patch_size_by_label.svg", "Tamaño medio de parche"),
        ("mean_vertex_coverage", "mean_vertex_coverage_by_label.svg", "Cobertura media de vértices"),
    ]:
        try:
            if _has_metric(rows, col):
                stats = fig_boxplot_by_label(rows, col, figs_dir, fname, title=title)
                _add(fname, title,
                     f"Boxplot de {col.replace('_', ' ')} por etiqueta.",
                     stats or "")
        except Exception as e:
            print(f"[FIGURES][WARN] {fname}: {e}")

    # positive_patch_fraction by split (positives only) — plain version
    for col, fname, title in [
        ("positive_patch_fraction", "positive_patch_fraction_by_split.svg",
         "Fracción de parches positivos por split (solo positivas)"),
        ("positive_vertex_fraction_hard", "positive_vertex_fraction_by_split.svg",
         "Fracción de vértices positivos por split (solo positivas)"),
    ]:
        try:
            if _has_metric(rows, col):
                fig_boxplot_by_split(rows, col, figs_dir, fname,
                                     label_filter="positive", title=title)
                _add(fname, title,
                     f"Distribución de {col.replace('_', ' ')} en proteínas positivas, desglosado por split.")
        except Exception as e:
            print(f"[FIGURES][WARN] {fname}: {e}")

    # ── Key thesis figures: combined split × label ──────────────────────────
    # Figure K1: Fracción de parches positivos por split (solo positivas, split × label).
    # Shows MIL signal sparsity: what fraction of patches in positive proteins are
    # actually labeled as binding sites. Low values (~1-5%) indicate high bag difficulty.
    try:
        if _has_metric(rows, "positive_patch_fraction"):
            fig_boxplot_by_label_and_split(
                rows, "positive_patch_fraction", figs_dir,
                "positive_patch_fraction_by_split_label.svg",
                title="Fracción de parches positivos (solo proteínas positivas)",
                ylabel="Fracción de parches positivos",
                label_filter="positive",
            )
            _add(
                "positive_patch_fraction_by_split_label.svg",
                "Fracción de parches positivos por split",
                "Qué fracción de los parches de una proteína positiva son sitio de unión. "
                "Valores bajos indican alta dificultad MIL (señal muy escasa en el bolso).",
            )
    except Exception as e:
        print(f"[FIGURES][WARN] positive_patch_fraction_by_split_label: {e}")

    # Figure K2: Concavidad media por split × label.
    # Tests whether positive proteins are systematically more concave than negatives.
    # If so, geometry drives prediction (legitimate signal or structural confound).
    try:
        if _has_metric(rows, "mean_concavity"):
            fig_boxplot_by_label_and_split(
                rows, "mean_concavity", figs_dir,
                "mean_concavity_by_split_label.svg",
                title="Concavidad media por split y etiqueta",
                ylabel="Concavidad media por vértice",
            )
            _add(
                "mean_concavity_by_split_label.svg",
                "Concavidad media por split y etiqueta",
                "Diferencia geométrica entre proteínas positivas y negativas. "
                "Si las positivas son más cóncavas, la red puede usar geometría como proxy. "
                "Consistencia entre splits indica que el efecto es real y no un artefacto.",
            )
    except Exception as e:
        print(f"[FIGURES][WARN] mean_concavity_by_split_label: {e}")

    # D. Concavity
    for col, fname, title in [
        ("q95_concavity", "q95_concavity_by_label.svg", "Percentil 95 de concavidad"),
        ("q99_concavity", "q99_concavity_by_label.svg", "Percentil 99 de concavidad"),
        ("mean_top_5pct_concavity", "mean_top_5pct_concavity_by_label.svg",
         "Concavidad media del 5pct mas profundo"),
        ("mean_top_1pct_concavity", "mean_top_1pct_concavity_by_label.svg",
         "Concavidad media del 1pct mas profundo"),
        ("n_high_concavity_vertices", "n_high_concavity_vertices_by_label.svg",
         "N vertices de alta concavidad"),
        ("high_concavity_component_count", "high_concavity_component_count_by_label.svg",
         "N regiones conectadas de alta concavidad"),
        ("largest_high_concavity_component_fraction", "largest_high_concavity_component_fraction_by_label.svg",
         "Fraccion en la mayor region de alta concavidad"),
        ("mean_concavity", "mean_concavity_by_label.svg", "Concavidad media"),
        ("max_concavity", "max_concavity_by_label.svg", "Concavidad máxima"),
        ("fraction_vertices_high_concavity", "fraction_vertices_high_concavity_by_label.svg",
         "Fracción de vértices de alta concavidad"),
    ]:
        try:
            if _has_metric(rows, col):
                fig_boxplot_by_label(rows, col, figs_dir, fname, title=title)
                _add(fname, title,
                     f"Boxplot comparando {col.replace('_', ' ')} entre positivas y negativas.")
        except Exception as e:
            print(f"[FIGURES][WARN] {fname}: {e}")

    # Concavity vs positive patch fraction
    if _has_metric(rows, "mean_concavity") and _has_metric(rows, "positive_patch_fraction"):
        try:
            fig_scatter(rows, "mean_concavity", "positive_patch_fraction", figs_dir,
                        "mean_concavity_vs_positive_patch_fraction.svg",
                        title="Fracción de parches positivos vs concavidad media",
                        xlabel="Concavidad media", ylabel="Fracción de parches positivos")
            _add("mean_concavity_vs_positive_patch_fraction.svg",
                 "Fracción positivos vs concavidad",
                 "Cada punto es una proteína positiva. Muestra si las proteínas con mayor concavidad tienden a tener más parches positivos.")
        except Exception as e:
            print(f"[FIGURES][WARN] concavity_vs_positive: {e}")

    # E. Features
    for feat in available_features[:max_feature_figs]:
        try:
            fname = f"feature_{feat}_mean_by_label.svg"
            fig_boxplot_by_label(rows, f"mean_{feat}", figs_dir, fname,
                                  title=f"{feat.replace('_', ' ').title()} media")
            _add(fname,
                 f"Distribución de {feat} media por etiqueta",
                 f"Compara los valores medios del feature {feat} entre proteínas positivas y negativas.")

            fname2 = f"feature_{feat}_distribution_by_label.svg"
            fig_feature_distribution(rows, feat, figs_dir, fname2)
            _add(fname2,
                 f"Distribución de {feat} media",
                 f"Histograma de la media de {feat} por proteína, separado por etiqueta.")
        except Exception as e:
            print(f"[FIGURES][WARN] feature_{feat}: {e}")

    # F. Correlations
    # Model input channels only. Each column is the per-protein mean of one
    # actual channel present in the preprocessed feature matrix.
    input_feature_cols = [
        f"mean_{feat}"
        for feat in available_features
        if _has_metric(rows, f"mean_{feat}")
    ]
    if len(input_feature_cols) >= 2:
        try:
            fig_correlation_heatmap(
                rows,
                input_feature_cols,
                figs_dir,
                "correlation_heatmap_model_inputs.svg",
                "Correlaciones entre características de entrada",
            )
            _add(
                "correlation_heatmap_model_inputs.svg",
                "Correlaciones entre características de entrada",
                "Correlación de Pearson entre las medias por proteína de todos "
                "los canales que entran al modelo. No incluye etiquetas, "
                "tamaño, geometría global ni métricas de evaluación.",
            )
        except Exception as e:
            print(f"[FIGURES][WARN] correlation_heatmap_model_inputs: {e}")

    # Pre-label / structural metrics only
    structural_cols = [c for c in [
        "n_vertices", "n_vertices_mesh", "n_faces_mesh", "n_residues",
        "n_chains", "surface_area", "mesh_surface_area", "mesh_volume",
        "bbox_diagonal", "bbox_volume", "bbox_aspect_ratio",
        "centroid_radius_mean", "radius_gyration", "surface_to_volume_ratio",
        "compactness_area_volume", "sphericity",
        "n_patches", "mean_patch_size", "median_patch_size",
        "mean_vertex_coverage", "max_vertex_coverage",
        "patches_per_vertex", "mean_patch_fraction_vertices",
        "mean_concavity", "std_concavity", "q95_concavity", "q99_concavity",
        "fraction_vertices_high_concavity", "high_concavity_component_count",
    ] if _has_metric(rows, c)]

    # Add a small base-feature context to the structural audit figure.
    for feat in available_features[:5]:
        col = f"mean_{feat}"
        if _has_metric(rows, col):
            structural_cols.append(col)

    if len(structural_cols) >= 3:
        try:
            fig_correlation_heatmap(rows, structural_cols, figs_dir,
                                    "correlation_heatmap_prelabel.svg",
                                    "Correlaciones: métricas estructurales y features")
            _add("correlation_heatmap_prelabel.svg",
                 "Mapa de calor de correlaciones (pre-label)",
                 "Correlaciones entre métricas estructurales, geométricas y de features. Útil para detectar colinealidad y sesgos.")
        except Exception as e:
            print(f"[FIGURES][WARN] correlation_heatmap_prelabel: {e}")

    # All numeric metrics
    all_numeric = [k for k in rows[0].keys()
                   if k not in ("protein_id", "label", "split", "format", "status",
                                "error_message", "warnings", "warning_count")
                   and _has_metric(rows, k)]
    all_numeric = all_numeric[:40]  # Cap at 40

    if len(all_numeric) >= 3:
        try:
            fig_correlation_heatmap(rows, all_numeric, figs_dir,
                                    "correlation_heatmap_all_metrics.svg",
                                    "Correlaciones: todas las métricas")
            _add("correlation_heatmap_all_metrics.svg",
                 "Mapa de calor de correlaciones (todas las métricas)",
                 "Incluye métricas estructurales y label-derived. Las correlaciones con métricas label-derived son esperables y no indican sesgo necesariamente.")
        except Exception as e:
            print(f"[FIGURES][WARN] correlation_heatmap_all: {e}")

    return figures_meta
