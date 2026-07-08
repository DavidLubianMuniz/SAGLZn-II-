"""
Report: generates a compact but complete audit_report.md.

The Markdown is built line-by-line without embedded trailing newlines. This is
important: Markdown tables must not contain blank lines between rows.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


ID_COLUMNS = {
    "protein_id", "label", "split", "format", "status",
    "error_message", "warnings",
}

BASE_FEATURES = {"shape_index", "ddc", "hbond", "charge", "hphob"}
EXTRA_FEATURES = {
    "carbonyl_o_6a", "carbonyl_o_8a", "carbonyl_pair_8a",
    "backbone_n_8a", "heteroatom_ons_8a", "contact_6a",
    "bfactor_z_8a", "aromatic_8a", "nearest_aromatic",
}
FEATURES = BASE_FEATURES | EXTRA_FEATURES


KNOWN_METRICS: Dict[str, Tuple[str, str, str, str]] = {
    # Identification / audit
    "protein_id": ("identification", "Directo del nombre de carpeta.", "Identificador de la proteina.", "Se usa para rastrear outliers o errores."),
    "label": ("identification", "Listas positiva/negativa; si faltan, metadata o etiquetas.", "Clase global de la proteina.", "Debe estar balanceada entre splits para evitar sesgos de evaluacion."),
    "split": ("identification", "Listas train/val/test.", "Particion experimental.", "Cada split debe tener distribucion similar de tamano, forma y concavidad."),
    "format": ("audit-only", "Detectado por layout de archivos.", "Formato de preprocesado.", "Diferencias por formato pueden indicar mezclas de pipelines."),
    "status": ("audit-only", "Resultado de carga y calculo.", "ok, missing_files o failed.", "Filtrar failed antes de interpretar sesgos."),
    "error_message": ("audit-only", "Excepcion truncada si falla.", "Motivo del fallo.", "Sirve para depurar preprocesado."),
    "warning_count": ("audit-only", "Numero de avisos acumulados.", "Calidad de carga/calculo.", "Valores altos pueden senalar proteinas problematicas."),
    # Size / metadata
    "n_vertices": ("structural", "Vertices de malla, metadata o inferencia por indices de parches.", "Tamano superficial discretizado.", "Si difiere por etiqueta, el modelo podria usar tamano como atajo."),
    "n_faces": ("structural", "Caras triangulares de malla o metadata.", "Complejidad de la triangulacion.", "Diferencias pueden ser tamano real o densidad de mallado."),
    "n_atoms": ("structural", "Campo metadata n_atoms/num_atoms.", "Tamano atomico de la proteina.", "Positivas con mas atomos pueden sesgar el clasificador."),
    "n_residues": ("structural", "Campo metadata n_residues/num_residues.", "Longitud de la proteina.", "Comparar pos/neg para descartar sesgo por longitud."),
    "n_chains": ("structural", "Campo metadata n_chains/num_chains.", "Numero de cadenas.", "Diferencias pueden mezclar monomeros y complejos."),
    "surface_area": ("structural", "Archivo surface_area.npy o area de triangulos si hay PLY.", "Area superficial total.", "Area mayor suele implicar mas oportunidades de sitios y mas parches."),
    "mesh_density": ("structural", "n_vertices / surface_area.", "Densidad de muestreo de la malla.", "Sesgo aqui indica diferencias de resolucion, no necesariamente biologicas."),
    # Mesh geometry
    "mesh_geometry_available": ("audit-only", "1 si hay vertices desde arrays o PLY; si no, 0.", "Disponibilidad de geometria.", "Si solo una clase tiene geometria, las metricas geometricas no son comparables."),
    "n_vertices_mesh": ("structural", "Numero de vertices leidos de vertices.npy o PLY.", "Tamano de malla real.", "Mismo uso que n_vertices, pero sin inferencia por patches."),
    "n_faces_mesh": ("structural", "Numero de triangulos leidos de faces.npy o PLY.", "Complejidad de superficie.", "Puede revelar diferencias de mallado o tamano."),
    "mesh_surface_area": ("structural", "Suma de areas de triangulos: 0.5*||cross(e1,e2)||.", "Area real de la malla.", "Comparar con surface_area para detectar inconsistencias."),
    "mesh_volume": ("structural", "Volumen absoluto de tetraedros formados por triangulos y origen.", "Volumen encerrado aproximado.", "Solo fiable si la malla esta cerrada y orientada razonablemente."),
    "bbox_x": ("structural", "max(x)-min(x).", "Extension de la caja en X.", "Ejes muy distintos pueden indicar proteinas alargadas."),
    "bbox_y": ("structural", "max(y)-min(y).", "Extension de la caja en Y.", "Interpretar junto a bbox_aspect_ratio."),
    "bbox_z": ("structural", "max(z)-min(z).", "Extension de la caja en Z.", "Interpretar junto a bbox_aspect_ratio."),
    "bbox_min_extent": ("structural", "Minimo de bbox_x/y/z.", "Menor dimension espacial.", "Bajo frente a max_extent implica forma aplanada/alargada."),
    "bbox_max_extent": ("structural", "Maximo de bbox_x/y/z.", "Mayor dimension espacial.", "Captura tamano extremo."),
    "bbox_diagonal": ("structural", "Norma de (bbox_x, bbox_y, bbox_z).", "Tamano global espacial.", "Buen proxy de proteinas grandes vs pequenas."),
    "bbox_volume": ("structural", "bbox_x*bbox_y*bbox_z.", "Volumen de caja envolvente.", "Sensible a proteinas alargadas y huecos."),
    "bbox_aspect_ratio": ("structural", "bbox_max_extent / bbox_min_extent.", "Alargamiento global.", "Valores altos indican geometria elongada."),
    "centroid_radius_mean": ("structural", "Media de distancias vertice-centroide.", "Extension radial media.", "Sesgo aqui implica superficies mas extendidas en una clase."),
    "centroid_radius_std": ("structural", "Desviacion de distancias vertice-centroide.", "Variabilidad radial.", "Alto sugiere forma irregular/alargada."),
    "centroid_radius_median": ("structural", "Mediana de distancias vertice-centroide.", "Radio robusto de superficie.", "Menos sensible a protrusiones que la media."),
    "centroid_radius_max": ("structural", "Maxima distancia vertice-centroide.", "Radio extremo.", "Detecta protrusiones o proteinas grandes."),
    "radius_gyration": ("structural", "sqrt(mean(radius^2)).", "Tamano radial tipo radio de giro.", "Comparar pos/neg como proxy robusto de tamano."),
    "equivalent_sphere_radius_area": ("structural", "sqrt(surface_area / 4pi).", "Radio de esfera con misma area.", "Convierte area a escala lineal comparable."),
    "equivalent_sphere_radius_volume": ("structural", "(3*mesh_volume/4pi)^(1/3).", "Radio de esfera con mismo volumen.", "Solo fiable si mesh_volume es fiable."),
    "surface_to_volume_ratio": ("structural", "surface_area / mesh_volume.", "Relacion superficie-volumen.", "Alto indica superficies menos compactas o volumen bajo."),
    "surface_area_to_bbox_volume": ("structural", "surface_area / bbox_volume.", "Area relativa a caja.", "Puede indicar plegamiento/compacidad relativa."),
    "compactness_area_volume": ("structural", "surface_area / mesh_volume^(2/3).", "Compacidad sin escala.", "Compara forma global independientemente del tamano."),
    "sphericity": ("structural", "pi^(1/3)*(6V)^(2/3)/A.", "Parecido a esfera: 1 es mas esferico.", "Bajo indica forma irregular o elongada."),
    "mean_face_area": ("structural", "Media de areas de triangulos.", "Tamano medio de triangulos.", "Sesgo puede ser resolucion de mallado."),
    "std_face_area": ("structural", "Std de areas de triangulos.", "Variabilidad absoluta de triangulos.", "Alto puede indicar mallado heterogeneo."),
    "median_face_area": ("structural", "Mediana de areas de triangulos.", "Tamano tipico de triangulo.", "Robusta a triangulos extremos."),
    "min_face_area": ("structural", "Minimo de areas de triangulos.", "Triangulo mas pequeno.", "Valores casi cero pueden indicar degeneracion."),
    "max_face_area": ("structural", "Maximo de areas de triangulos.", "Triangulo mas grande.", "Outliers pueden indicar artefactos de malla."),
    "face_area_cv": ("structural", "std_face_area / mean_face_area.", "Heterogeneidad relativa de triangulos.", "Comparar por etiqueta para descartar sesgo de preprocesado."),
    # Patches
    "n_patches": ("structural", "Longitud de etiquetas o indices de patches.", "Numero de patches.", "Normalmente correlaciona con n_vertices."),
    "mean_patch_size": ("structural", "Media de vertices validos por patch.", "Tamano local medio.", "Diferencias cambian el contexto que ve el modelo."),
    "median_patch_size": ("structural", "Mediana de vertices validos por patch.", "Tamano local tipico.", "Robusto a patches extremos."),
    "std_patch_size": ("structural", "Std de tamanos de patch.", "Variabilidad de patches.", "Alto puede indicar sampling irregular."),
    "q25_patch_size": ("structural", "Percentil 25 de tamanos de patch.", "Tamano bajo tipico.", "Detecta patches pequenos sistematicos."),
    "q75_patch_size": ("structural", "Percentil 75 de tamanos de patch.", "Tamano alto tipico.", "Detecta patches grandes sistematicos."),
    "min_patch_size": ("structural", "Minimo de tamanos validos.", "Patch mas pequeno.", "Cero o muy bajo puede indicar borde/artefacto."),
    "max_patch_size": ("structural", "Maximo de tamanos validos.", "Patch mas grande.", "Diferencias cambian receptive field."),
    "mean_vertex_coverage": ("structural", "Media de cuantas veces aparece cada vertice en patches.", "Cobertura media de vertices.", "Sesgo aqui afecta redundancia de informacion."),
    "max_vertex_coverage": ("structural", "Maximo de cobertura por vertice.", "Vertice mas repetido.", "Alto puede indicar hubs o sampling desigual."),
    "mean_patch_effective_radius": ("structural", "Reservado; actualmente no calculado.", "Radio efectivo medio de patch.", "Si se calcula, compara escala local real."),
    "truncated_patch_fraction": ("structural", "Reservado; actualmente no calculado.", "Fraccion de patches truncados.", "Ayuda a detectar patches cortados por limite maximo."),
    "patches_per_vertex": ("structural", "n_patches / n_vertices.", "Numero de patches normalizado por tamano.", "Compara densidad de patches sin depender del tamano."),
    "mean_patch_fraction_vertices": ("structural", "mean_patch_size / n_vertices.", "Fraccion media de superficie cubierta por patch.", "Sesgo indica contexto relativo distinto."),
    "max_patch_fraction_vertices": ("structural", "max_patch_size / n_vertices.", "Fraccion maxima de superficie cubierta por patch.", "Detecta patches dominantes en proteinas pequenas."),
    # Labels
    "n_positive_patches": ("label-derived", "Suma de labels patch >= 0.5.", "Numero de patches positivos.", "No usar como sesgo pos/neg; define la etiqueta."),
    "positive_patch_fraction": ("label-derived", "n_positive_patches / n_patches.", "Extension relativa del sitio positivo.", "Usar solo dentro de positivas o por split."),
    "n_positive_patches_center": ("label-derived", "Suma de labels_center si existe.", "Patches con centro positivo.", "Describe criterio centro del sitio."),
    "positive_patch_fraction_center": ("label-derived", "n_positive_patches_center / n_patches.", "Extension por criterio centro.", "Comparar entre splits de positivas."),
    "n_positive_patches_any": ("label-derived", "Suma de labels_any si existe.", "Patches que tocan zona positiva.", "Suele ser mayor que center."),
    "positive_patch_fraction_any": ("label-derived", "n_positive_patches_any / n_patches.", "Extension positiva por contacto.", "Comparar entre splits de positivas."),
    "n_positive_vertices_hard": ("label-derived", "Suma de vertex_label_hard >= 0.5.", "Vertices positivos hard.", "No usar para sesgo pos/neg global."),
    "positive_vertex_fraction_hard": ("label-derived", "n_positive_vertices_hard / n_vertices_with_label.", "Fraccion de vertices positivos.", "Usar para medir extension del sitio."),
    "n_vertices_with_label": ("label-derived", "Longitud de vertex_label_hard.", "Vertices con etiqueta hard.", "Debe ser compatible con n_vertices."),
    "mean_soft_label": ("label-derived", "Media de vertex_label_soft.", "Etiqueta soft media.", "Mide intensidad/extension soft."),
    "max_soft_label": ("label-derived", "Maximo de vertex_label_soft.", "Etiqueta soft maxima.", "Cercano a 1 indica sitio claro."),
    "median_soft_label": ("label-derived", "Mediana de vertex_label_soft.", "Etiqueta soft tipica.", "Normalmente baja si sitios son pequenos."),
    "q95_soft_label": ("label-derived", "Percentil 95 de vertex_label_soft.", "Cola alta de etiqueta soft.", "Mide senal fuerte localizada."),
    "n_ignore_vertices": ("label-derived", "Suma de ignore_mask >= 0.5.", "Vertices ignorados.", "Sesgo aqui puede afectar entrenamiento."),
    "ignore_vertex_fraction": ("label-derived", "n_ignore_vertices / len(ignore_mask).", "Fraccion ignorada.", "Debe ser similar entre splits/labels."),
    "mean_patch_soft_max": ("label-derived", "Reservado; actualmente no calculado.", "Max soft medio por patch.", "Si existe, describe extension soft por patch."),
    "max_patch_soft_max": ("label-derived", "Reservado; actualmente no calculado.", "Maximo soft por patch.", "Detecta patches con senal muy fuerte."),
    "mean_patch_positive_fraction": ("label-derived", "Reservado; actualmente no calculado.", "Fraccion positiva media por patch.", "Mide extension local del sitio."),
    # Concavity
    "mean_concavity": ("concavity", "Media de concavity por vertice.", "Concavidad media global.", "Sesgo fuerte sugiere detector de cavidades."),
    "std_concavity": ("concavity", "Std de concavity.", "Variabilidad de curvatura hacia dentro.", "Alto indica mezcla de zonas planas y cavidades."),
    "median_concavity": ("concavity", "Mediana de concavity.", "Concavidad tipica.", "Robusta a cavidades extremas."),
    "q25_concavity": ("concavity", "Percentil 25.", "Cola baja/convexa.", "Ayuda a ver asimetria de curvatura."),
    "q75_concavity": ("concavity", "Percentil 75.", "Concavidad alta tipica.", "Mas informativa que la media si hay cavidades localizadas."),
    "min_concavity": ("concavity", "Minimo de concavity.", "Mayor convexidad/local minima.", "Outliers pueden ser ruido de normales."),
    "max_concavity": ("concavity", "Maximo de concavity.", "Cavidad puntual mas profunda.", "Muy sensible a ruido; mirar tambien q95/q99."),
    "fraction_vertices_high_concavity": ("concavity", "Fraccion con concavity > umbral.", "Extension de alta concavidad.", "Si difiere por etiqueta, posible atajo estructural."),
    "n_concavity_vertices": ("concavity", "Numero de valores de concavity.", "Cobertura de concavidad.", "Debe ser comparable con n_vertices."),
    "q90_concavity": ("concavity", "Percentil 90.", "Cola alta de concavidad.", "Mide cavidades sin depender de un unico maximo."),
    "q95_concavity": ("concavity", "Percentil 95.", "Cavidades profundas robustas.", "Buena metrica de sesgo por bolsillos."),
    "q99_concavity": ("concavity", "Percentil 99.", "Cavidades extremas robustas.", "Mas estable que max_concavity."),
    "mean_top_5pct_concavity": ("concavity", "Media de valores >= q95.", "Intensidad media del 5% mas concavo.", "Resume profundidad de cavidades."),
    "mean_top_1pct_concavity": ("concavity", "Media de valores >= q99.", "Intensidad extrema del 1% mas concavo.", "Detecta cavidades muy profundas."),
    "high_concavity_threshold_used": ("concavity", "Umbral fijo o percentil segun CLI.", "Corte usado para alta concavidad.", "Necesario para reproducir n_high/fraction_high."),
    "n_high_concavity_vertices": ("concavity", "Conteo de concavity > umbral usado.", "Cantidad absoluta de vertices concavos.", "Correlaciona con tamano; mirar tambien fraccion."),
    "n_deep_concavity_vertices": ("concavity", "Conteo de concavity >= q95.", "Vertices en cola profunda.", "Por definicion alrededor del 5% si hay valores finitos."),
    "high_concavity_component_count": ("concavity", "Componentes conectadas de vertices high usando caras.", "Numero aproximado de cavidades/regiones.", "Mas regiones puede facilitar atajos por bolsillos."),
    "largest_high_concavity_component_size": ("concavity", "Tamano de la componente high mas grande.", "Mayor region concava.", "Comparar con n_high para ver concentracion."),
    "largest_high_concavity_component_fraction": ("concavity", "largest_component / n_high.", "Concentracion de alta concavidad.", "Cerca de 1 indica una cavidad dominante."),
    "mean_high_concavity_component_size": ("concavity", "Media de tamanos de componentes high.", "Tamano medio de cavidades.", "Diferencias pueden indicar morfologia distinta."),
    # Zn metadata
    "n_valid_zn_sites": ("label-derived", "Metadata zn.n_valid.", "Sitios Zn validos.", "Describe positivos; no comparar contra negativos como sesgo."),
    "n_rejected_zn_sites": ("audit-only", "Metadata zn.n_rejected.", "Candidatos Zn rechazados.", "Valores altos pueden indicar filtrado fuerte."),
    "n_total_zn_candidates": ("audit-only", "Metadata zn.n_total/n_candidates.", "Candidatos Zn totales.", "Ayuda a auditar preparacion de etiquetas."),
    "mean_site_confidence": ("label-derived", "Metadata zn.mean_confidence.", "Confianza media de sitios.", "Baja confianza puede crear etiquetas ruidosas."),
    "min_site_confidence": ("label-derived", "Metadata zn.min_confidence.", "Confianza minima.", "Outliers bajos merecen revision."),
    "max_site_confidence": ("label-derived", "Metadata zn.max_confidence.", "Confianza maxima.", "Sitios claros deberian tener valores altos."),
}


def _escape_md_table(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _format_val(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "-"
    if isinstance(val, (np.integer,)):
        return str(int(val))
    if isinstance(val, (np.floating, float)):
        val = float(val)
        if not np.isfinite(val):
            return "-"
        if abs(val) >= 10000 or (0 < abs(val) < 0.001):
            return f"{val:.3e}"
        return f"{val:.{decimals}f}"
    return str(val)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float, np.integer, np.floating)) and np.isfinite(val)


def _values(rows: Sequence[Dict[str, Any]], metric: str, *, label: Optional[str] = None) -> np.ndarray:
    vals = []
    for row in rows:
        if label is not None and row.get("label") != label:
            continue
        value = row.get(metric)
        if _is_number(value):
            vals.append(float(value))
    return np.asarray(vals, dtype=np.float64)


def _stats(vals: np.ndarray) -> Dict[str, Any]:
    if len(vals) == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {
        "n": int(len(vals)),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "std": float(np.std(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    if not rows:
        return ["_Sin datos disponibles._"]
    out = [
        "| " + " | ".join(_escape_md_table(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(_escape_md_table(cell) for cell in row) + " |")
    return out


def _add_table(lines: List[str], headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    lines.extend(_table(headers, rows))
    lines.append("")


def _anchor(title: str) -> str:
    text = title.lower()
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", "-", text).strip("-")


def _observed_columns(rows: Sequence[Dict[str, Any]]) -> List[str]:
    keys = set()
    for row in rows:
        keys.update(row.keys())
    preferred = [
        "protein_id", "label", "split", "format", "status", "error_message", "warning_count",
        "n_vertices", "n_faces", "n_atoms", "n_residues", "n_chains", "surface_area", "mesh_density",
        "n_vertices_mesh", "n_faces_mesh", "mesh_surface_area", "mesh_volume", "bbox_diagonal",
        "bbox_volume", "bbox_aspect_ratio", "centroid_radius_mean", "radius_gyration",
        "surface_to_volume_ratio", "compactness_area_volume", "sphericity", "face_area_cv",
        "n_patches", "mean_patch_size", "median_patch_size", "mean_vertex_coverage",
        "patches_per_vertex", "mean_patch_fraction_vertices",
        "positive_patch_fraction", "positive_vertex_fraction_hard",
        "mean_concavity", "q95_concavity", "q99_concavity", "mean_top_5pct_concavity",
        "fraction_vertices_high_concavity", "high_concavity_component_count",
    ]
    ordered = [k for k in preferred if k in keys]
    ordered.extend(sorted(k for k in keys if k not in ordered))
    return ordered


def _bias_by_metric(bias_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("metric")): row for row in bias_rows if row.get("metric")}


def _infer_category(metric: str, bias_lookup: Dict[str, Dict[str, Any]]) -> str:
    if metric in bias_lookup and bias_lookup[metric].get("category"):
        return str(bias_lookup[metric]["category"])
    if metric in KNOWN_METRICS:
        return KNOWN_METRICS[metric][0]
    if _feature_stat(metric) is not None:
        return "feature-derived"
    name = metric.lower()
    if "concav" in name:
        return "concavity"
    if "positive" in name or "label" in name or "soft" in name or "zn" in name:
        return "label-derived"
    if any(token in name for token in ("vertex", "face", "mesh", "surface", "volume", "bbox", "patch", "radius")):
        return "structural"
    return "other"


def _feature_stat(metric: str) -> Optional[Tuple[str, str]]:
    for stat in ("mean", "std", "median", "q25", "q75", "min", "max", "fraction_nan", "fraction_inf"):
        prefix = f"{stat}_"
        if metric.startswith(prefix):
            feat = metric[len(prefix):]
            if feat in FEATURES:
                return stat, feat
    return None


def _metric_doc(metric: str, bias_lookup: Dict[str, Dict[str, Any]]) -> Tuple[str, str, str, str]:
    if metric in KNOWN_METRICS:
        return KNOWN_METRICS[metric]

    feat_info = _feature_stat(metric)
    if feat_info is not None:
        stat, feat = feat_info
        calc = {
            "mean": "Media de todos los valores finitos del feature muestreados en la proteina.",
            "std": "Desviacion estandar de los valores finitos del feature.",
            "median": "Mediana de los valores finitos del feature.",
            "q25": "Percentil 25 de los valores finitos del feature.",
            "q75": "Percentil 75 de los valores finitos del feature.",
            "min": "Minimo finito del feature.",
            "max": "Maximo finito del feature.",
            "fraction_nan": "Numero de NaN dividido por numero total de valores muestreados.",
            "fraction_inf": "Numero de Inf dividido por numero total de valores muestreados.",
        }[stat]
        meaning = f"Resumen {stat} del feature {feat}."
        interp = "Diferencias pos/neg pueden indicar atajos fisicoquimicos o de curvatura local."
        if stat in ("fraction_nan", "fraction_inf"):
            interp = "Valores altos indican problemas numericos del preprocesado."
        return "feature-derived", calc, meaning, interp

    category = _infer_category(metric, bias_lookup)
    return category, "Columna generada por el audit.", "Metrica no documentada explicitamente.", "Revisar protein_metrics.csv y codigo si aparece como sesgo alto."


def _metric_presence(rows: Sequence[Dict[str, Any]], metric: str) -> Tuple[int, int]:
    present = sum(1 for row in rows if row.get(metric) is not None)
    finite = sum(1 for row in rows if _is_number(row.get(metric)))
    return present, finite


def _severity_rank(row: Dict[str, Any]) -> Tuple[int, float]:
    order = {"problematic": 0, "warning": 1, "acceptable": 2, "ideal": 3, "unknown": 4}
    smd = row.get("SMD")
    return order.get(str(row.get("severity")), 5), -abs(float(smd)) if _is_number(smd) else 0.0


def _metric_result_rows(
    rows: Sequence[Dict[str, Any]],
    metrics: Sequence[str],
    bias_lookup: Dict[str, Dict[str, Any]],
) -> List[List[Any]]:
    result = []
    for metric in metrics:
        if not any(row.get(metric) is not None for row in rows):
            continue
        pos = _stats(_values(rows, metric, label="positive"))
        neg = _stats(_values(rows, metric, label="negative"))
        bias = bias_lookup.get(metric, {})
        result.append([
            metric,
            _infer_category(metric, bias_lookup),
            pos["n"],
            _format_val(pos["mean"]),
            _format_val(pos["median"]),
            neg["n"],
            _format_val(neg["mean"]),
            _format_val(neg["median"]),
            _format_val(bias.get("SMD")),
            bias.get("severity", "-"),
        ])
    return result


def _split_label_rows(rows: Sequence[Dict[str, Any]]) -> List[List[Any]]:
    split_names = ["train", "val", "test", "unknown"]
    out = []
    for split in split_names:
        pos = sum(1 for r in rows if r.get("split") == split and r.get("label") == "positive")
        neg = sum(1 for r in rows if r.get("split") == split and r.get("label") == "negative")
        unk = sum(1 for r in rows if r.get("split") == split and r.get("label") not in ("positive", "negative"))
        total = pos + neg + unk
        if total:
            out.append([split, pos, neg, unk, total])
    return out


def _category_summary_rows(bias_rows: Sequence[Dict[str, Any]]) -> List[List[Any]]:
    counts: Dict[str, Counter] = defaultdict(Counter)
    for row in bias_rows:
        counts[str(row.get("category", "other"))][str(row.get("severity", "unknown"))] += 1
    rows = []
    for category in sorted(counts):
        c = counts[category]
        rows.append([
            category,
            sum(c.values()),
            c.get("problematic", 0),
            c.get("warning", 0),
            c.get("acceptable", 0),
            c.get("ideal", 0),
            c.get("unknown", 0),
        ])
    return rows


def _top_bias_rows(bias_rows: Sequence[Dict[str, Any]], *, categories: Optional[Iterable[str]] = None, limit: int = 20) -> List[List[Any]]:
    allowed = set(categories) if categories else None
    selected = [
        row for row in bias_rows
        if row.get("SMD") is not None and (allowed is None or row.get("category") in allowed)
    ]
    selected = sorted(selected, key=_severity_rank)[:limit]
    return [[
        row.get("metric"),
        row.get("category"),
        _format_val(row.get("pos_mean")),
        _format_val(row.get("neg_mean")),
        _format_val(row.get("diff_mean")),
        _format_val(row.get("ratio_mean")),
        _format_val(row.get("SMD")),
        _format_val(row.get("cliffs_delta")),
        row.get("severity", "-"),
    ] for row in selected]


def _outlier_rows(rows: Sequence[Dict[str, Any]], metrics: Sequence[str], limit: int = 20) -> List[List[Any]]:
    out = []
    for metric in metrics:
        vals = _values(rows, metric)
        if len(vals) < 4:
            continue
        q25, q75 = np.percentile(vals, [25, 75])
        iqr = q75 - q25
        if iqr <= 0:
            continue
        low, high = q25 - 1.5 * iqr, q75 + 1.5 * iqr
        n_out = int(np.sum((vals < low) | (vals > high)))
        if n_out:
            out.append([metric, len(vals), n_out, _format_val(n_out / len(vals)), _format_val(low), _format_val(high)])
    out.sort(key=lambda r: (-r[2], r[0]))
    return out[:limit]


def _figure_group(filename: str) -> str:
    name = filename.lower()
    if "composition" in name:
        return "Composicion"
    if "correlation" in name:
        return "Correlaciones"
    if "feature_" in name:
        return "Features fisicoquimicas"
    if "concavity" in name:
        return "Concavidad y cavidades"
    if "patch" in name or "coverage" in name:
        return "Parches y etiquetas"
    if any(token in name for token in ("vertex", "surface", "mesh", "volume", "bbox", "radius", "sphericity", "compact", "face_area")):
        return "Tamano y forma global"
    return "Otras"


def _append_figure(lines: List[str], output_dir: str, fig: Dict[str, str]) -> None:
    filename = fig.get("filename")
    if not filename:
        return
    full_path = os.path.join(output_dir, "figures", filename)
    if not os.path.exists(full_path):
        return
    title = fig.get("title") or filename
    desc = fig.get("description") or ""
    lines.append(f"#### {title}")
    lines.append(f"![{_escape_md_table(title)}](figures/{filename})")
    if desc:
        lines.append(f"*{desc}*")
    stats = fig.get("stats")
    if stats:
        lines.append("")
        lines.append("```text")
        lines.extend(str(stats).strip().splitlines())
        lines.append("```")
    lines.append("")


def generate_audit_report(
    output_dir: str,
    preprocessed_root: str,
    positive_list: Optional[str],
    negative_list: Optional[str],
    train_list: Optional[str],
    val_list: Optional[str],
    test_list: Optional[str],
    n_total: int,
    n_ok: int,
    n_missing: int,
    n_failed: int,
    protein_metrics_csv: str,
    group_summary_csv: str,
    bias_comparison_csv: str,
    figures_meta: List[Dict[str, str]],
    bias_rows: List[Dict[str, Any]],
    available_features: List[str],
    high_concavity_threshold: float,
    rows: List[Dict[str, Any]],
) -> str:
    report_path = os.path.join(output_dir, "audit_report.md")
    bias_lookup = _bias_by_metric(bias_rows)
    observed = _observed_columns(rows)
    metric_columns = [c for c in observed if c not in ID_COLUMNS]
    numeric_metrics = [c for c in metric_columns if any(_is_number(r.get(c)) for r in rows)]

    lines: List[str] = []
    add = lines.append

    title_sections = [
        "Resumen ejecutivo",
        "Configuracion del analisis",
        "Como interpretar el audit",
        "Diccionario completo de metricas",
        "Resultados globales",
        "Resultados por familias de metricas",
        "Sesgos positivo vs negativo",
        "Outliers y calidad de datos",
        "Graficas generadas",
        "Recomendaciones",
        "Archivos generados",
    ]

    add("# Informe de Auditoria del Dataset")
    add("")
    add(f"**Generado:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add(f"**Root analizada:** `{preprocessed_root}`")
    add("")
    add("## Indice")
    for i, section in enumerate(title_sections, start=1):
        add(f"{i}. [{section}](#{i}-{_anchor(section)})")
    add("")

    add("## 1. Resumen ejecutivo")
    add("")
    add(
        "Este informe audita el dataset preprocesado para detectar sesgos que podrian "
        "permitir a un modelo distinguir proteinas positivas y negativas usando atajos "
        "globales: tamano, forma, resolucion de malla, cobertura de parches, concavidad "
        "general o distribuciones fisicoquimicas, en vez de aprender patrones locales "
        "especificos de union a Zn."
    )
    add("")
    _add_table(lines, ["Concepto", "Valor"], [
        ["Proteinas totales", n_total],
        ["Proteinas ok", n_ok],
        ["Proteinas con archivos faltantes", n_missing],
        ["Proteinas fallidas", n_failed],
        ["Features base detectadas", ", ".join(available_features) if available_features else "Ninguna"],
        ["Umbral de alta concavidad", high_concavity_threshold],
    ])

    add("## 2. Configuracion del analisis")
    add("")
    _add_table(lines, ["Parametro", "Valor"], [
        ["Root preprocesada", f"`{preprocessed_root}`"],
        ["Lista positivas", f"`{positive_list or 'No especificada'}`"],
        ["Lista negativas", f"`{negative_list or 'No especificada'}`"],
        ["Train list", f"`{train_list or 'No especificada'}`"],
        ["Val list", f"`{val_list or 'No especificada'}`"],
        ["Test list", f"`{test_list or 'No especificada'}`"],
        ["Archivo protein_metrics", f"`{protein_metrics_csv}`"],
        ["Archivo group_summary", f"`{group_summary_csv}`"],
        ["Archivo bias_comparison", f"`{bias_comparison_csv}`"],
    ])

    add("## 3. Como interpretar el audit")
    add("")
    add("El audit compara metricas por proteina entre etiquetas `positive` y `negative`.")
    add("")
    _add_table(lines, ["Medida", "Como se calcula", "Interpretacion"], [
        ["SMD", "(media_pos - media_neg) / sqrt((std_pos^2 + std_neg^2)/2)", "Tamano de efecto estandarizado; el signo indica direccion."],
        ["Cohen's d", "Diferencia de medias con desviacion pooled ponderada por n", "Similar a SMD; util como referencia estadistica."],
        ["Cliff's delta", "Dominancia no parametrica entre pares pos/neg", "1 significa que todos los positivos son mayores que los negativos."],
        ["Mann-Whitney p", "Test no parametrico de distribuciones", "p bajo sugiere distribuciones distintas; no mide tamano del efecto."],
        ["KS p", "Test Kolmogorov-Smirnov", "Detecta cambios de forma de distribucion."],
    ])
    _add_table(lines, ["Severidad SMD", "Rango", "Lectura practica"], [
        ["ideal", "|SMD| < 0.1", "Diferencia pequena."],
        ["acceptable", "0.1 <= |SMD| < 0.2", "Diferencia leve; vigilar si es biologicamente relevante."],
        ["warning", "0.2 <= |SMD| < 0.5", "Posible sesgo; revisar graficas y evaluar estratificado."],
        ["problematic", "|SMD| >= 0.5", "Sesgo fuerte; el modelo podria explotar esta variable."],
    ])
    add("Las metricas `label-derived` describen la etiqueta o su extension. Son utiles para caracterizar positivos, pero no deben usarse como evidencia directa de sesgo positivo-vs-negativo porque por definicion las negativas tienen poca o ninguna senal positiva.")
    add("")

    add("## 4. Diccionario completo de metricas")
    add("")
    add("Esta seccion lista todas las columnas observadas en `protein_metrics.csv`. La columna `n/finitos` indica cuantas proteinas tienen valor no nulo y cuantas tienen valor numerico finito.")
    add("")
    by_category: Dict[str, List[List[Any]]] = defaultdict(list)
    for metric in observed:
        category, calc, meaning, interp = _metric_doc(metric, bias_lookup)
        present, finite = _metric_presence(rows, metric)
        by_category[category].append([metric, f"{present}/{finite}", calc, meaning, interp])
    category_order = ["identification", "audit-only", "structural", "concavity", "feature-derived", "label-derived", "other"]
    for category in category_order:
        entries = by_category.get(category)
        if not entries:
            continue
        add(f"### {category}")
        add("")
        _add_table(lines, ["Metrica", "n/finitos", "Como se calcula", "Que significa", "Como interpretarla"], entries)

    add("## 5. Resultados globales")
    add("")
    status_counts = Counter(str(r.get("status", "unknown")) for r in rows)
    label_counts = Counter(str(r.get("label", "unknown")) for r in rows)
    format_counts = Counter(str(r.get("format", "unknown")) for r in rows)
    _add_table(lines, ["Status", "N"], sorted(status_counts.items()))
    _add_table(lines, ["Etiqueta", "N"], sorted(label_counts.items()))
    _add_table(lines, ["Formato", "N"], sorted(format_counts.items()))
    add("### Composicion por split y etiqueta")
    add("")
    _add_table(lines, ["Split", "Positivas", "Negativas", "Unknown", "Total"], _split_label_rows(rows))

    add("## 6. Resultados por familias de metricas")
    add("")
    important_groups = [
        ("Tamano y forma global", [
            "n_vertices", "n_vertices_mesh", "n_faces_mesh", "n_residues", "surface_area",
            "mesh_surface_area", "mesh_volume", "bbox_diagonal", "bbox_volume",
            "bbox_aspect_ratio", "centroid_radius_mean", "radius_gyration",
            "surface_to_volume_ratio", "compactness_area_volume", "sphericity", "face_area_cv",
        ]),
        ("Parches y cobertura", [
            "n_patches", "mean_patch_size", "median_patch_size", "std_patch_size",
            "mean_vertex_coverage", "max_vertex_coverage", "patches_per_vertex",
            "mean_patch_fraction_vertices", "max_patch_fraction_vertices",
        ]),
        ("Concavidad y cavidades", [
            "mean_concavity", "std_concavity", "median_concavity", "q75_concavity",
            "q90_concavity", "q95_concavity", "q99_concavity", "max_concavity",
            "mean_top_5pct_concavity", "mean_top_1pct_concavity",
            "fraction_vertices_high_concavity", "n_high_concavity_vertices",
            "high_concavity_component_count", "largest_high_concavity_component_fraction",
        ]),
        ("Etiquetas y extension del sitio", [
            "positive_patch_fraction", "positive_vertex_fraction_hard",
            "n_positive_patches", "n_positive_vertices_hard",
            "n_valid_zn_sites", "mean_site_confidence",
        ]),
    ]
    for group_name, group_metrics in important_groups:
        add(f"### {group_name}")
        add("")
        result_rows = _metric_result_rows(rows, group_metrics, bias_lookup)
        _add_table(lines, ["Metrica", "Categoria", "n pos", "media pos", "mediana pos", "n neg", "media neg", "mediana neg", "SMD", "severidad"], result_rows)

    feature_metrics = []
    for feat in sorted(available_features):
        feature_metrics.extend([f"mean_{feat}", f"std_{feat}", f"median_{feat}", f"q25_{feat}", f"q75_{feat}", f"fraction_nan_{feat}", f"fraction_inf_{feat}"])
    if feature_metrics:
        add("### Features fisicoquimicas/base")
        add("")
        _add_table(lines, ["Metrica", "Categoria", "n pos", "media pos", "mediana pos", "n neg", "media neg", "mediana neg", "SMD", "severidad"], _metric_result_rows(rows, feature_metrics, bias_lookup))

    add("## 7. Sesgos positivo vs negativo")
    add("")
    add("Primero se resume cuantas metricas caen en cada severidad por familia. Despues se muestran los mayores sesgos ordenados por severidad y |SMD|.")
    add("")
    _add_table(lines, ["Categoria", "Metricas", "Problematic", "Warning", "Acceptable", "Ideal", "Unknown"], _category_summary_rows(bias_rows))
    add("### Top sesgos pre-label")
    add("")
    _add_table(lines, ["Metrica", "Categoria", "media pos", "media neg", "dif", "ratio", "SMD", "Cliff", "severidad"], _top_bias_rows(bias_rows, categories=["structural", "concavity", "feature-derived", "other"], limit=25))
    add("### Top sesgos label-derived")
    add("")
    _add_table(lines, ["Metrica", "Categoria", "media pos", "media neg", "dif", "ratio", "SMD", "Cliff", "severidad"], _top_bias_rows(bias_rows, categories=["label-derived"], limit=12))

    add("## 8. Outliers y calidad de datos")
    add("")
    add("Los outliers se detectan con la regla IQR: valores fuera de [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. No son necesariamente errores, pero conviene inspeccionarlos si coinciden con sesgos fuertes.")
    add("")
    _add_table(lines, ["Metrica", "n", "outliers", "fraccion", "limite bajo", "limite alto"], _outlier_rows(rows, numeric_metrics, limit=25))

    add("## 9. Graficas generadas")
    add("")
    add("Todas las graficas usan las metricas de `protein_metrics.csv`. Los boxplots comparan positivas vs negativas; los scatter muestran relaciones entre metricas y ayudan a ver si un sesgo esta explicado por otra variable, por ejemplo tamano vs concavidad.")
    add("")
    grouped_figs: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for fig in figures_meta:
        grouped_figs[_figure_group(str(fig.get("filename", "")))].append(fig)
    figure_order = [
        "Composicion", "Tamano y forma global", "Parches y etiquetas",
        "Concavidad y cavidades", "Features fisicoquimicas", "Correlaciones", "Otras",
    ]
    for group in figure_order:
        figs = grouped_figs.get(group)
        if not figs:
            continue
        add(f"### {group}")
        add("")
        for fig in figs:
            _append_figure(lines, output_dir, fig)

    add("## 10. Recomendaciones")
    add("")
    recs: List[str] = []
    problematic_prelabel = [
        r for r in bias_rows
        if r.get("severity") == "problematic" and r.get("category") in ("structural", "concavity", "feature-derived", "other")
    ]
    warning_prelabel = [
        r for r in bias_rows
        if r.get("severity") == "warning" and r.get("category") in ("structural", "concavity", "feature-derived", "other")
    ]
    if problematic_prelabel:
        names = ", ".join(str(r.get("metric")) for r in sorted(problematic_prelabel, key=_severity_rank)[:8])
        recs.append(f"Hay sesgos problematicos pre-label en: {names}. Revisar matching de negativos y evaluar el modelo estratificado por estas variables.")
    elif warning_prelabel:
        names = ", ".join(str(r.get("metric")) for r in sorted(warning_prelabel, key=_severity_rank)[:8])
        recs.append(f"Hay sesgos moderados pre-label en: {names}. Conviene comprobar si el rendimiento cambia por estratos.")
    else:
        recs.append("No se detectan sesgos pre-label fuertes segun SMD. Mantener evaluacion estratificada como control.")
    if any(r.get("metric") in ("mean_concavity", "q95_concavity", "fraction_vertices_high_concavity") and r.get("severity") in ("warning", "problematic") for r in bias_rows):
        recs.append("La concavidad muestra diferencias relevantes. Si el modelo rinde bien solo en proteinas concavas, podria estar aprendiendo un detector de cavidades.")
    if any(r.get("metric") in ("n_vertices", "surface_area", "bbox_diagonal", "mesh_volume") and r.get("severity") in ("warning", "problematic") for r in bias_rows):
        recs.append("El tamano global difiere entre etiquetas. Considerar muestreo/matching por tamano o reportar rendimiento por bins de tamano.")
    if any(r.get("metric", "").startswith("fraction_nan_") and r.get("severity") in ("warning", "problematic") for r in bias_rows):
        recs.append("Hay diferencias en NaN/Inf de features. Revisar el preprocesado antes de entrenar.")
    for rec in recs:
        add(f"- {rec}")
    add("")

    add("## 11. Archivos generados")
    add("")
    _add_table(lines, ["Archivo", "Descripcion"], [
        ["`protein_metrics.csv`", "Una fila por proteina con todas las metricas calculadas."],
        ["`group_summary.csv`", "Resumen estadistico por label, split y split+label."],
        ["`bias_comparison.csv`", "Comparacion positive vs negative con SMD, Cohen's d, Cliff's delta y tests."],
        ["`strata_assignments.csv`", "Estratos para evaluacion por concavidad/tamano/extension positiva."],
        ["`figures/*.svg`", "Graficas usadas en este informe."],
        ["`audit_report.md`", "Este informe."],
    ])

    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")
    return report_path
