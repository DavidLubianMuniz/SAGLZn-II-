from enum import Enum


class VertexFeature(str, Enum):
    SHAPE_INDEX       = "shape_index"
    DDC               = "ddc"
    HBOND             = "hbond"
    CHARGE            = "charge"
    HPHOB             = "hphob"

    CARBONYL_O_6A     = "carbonyl_o_6a"
    CARBONYL_O_8A     = "carbonyl_o_8a"
    CARBONYL_PAIR_8A  = "carbonyl_pair_8a"
    BACKBONE_N_8A     = "backbone_n_8a"
    HETEROATOM_ONS_8A = "heteroatom_ons_8a"
    CONTACT_6A        = "contact_6a"
    BFACTOR_Z_8A      = "bfactor_z_8a"
    AROMATIC_8A       = "aromatic_8a"
    NEAREST_AROMATIC  = "nearest_aromatic"
    ZN_LEWIS_DONOR    = "zn_lewis_donor"
    ZN_LEWIS_STRICT   = "zn_lewis_strict"
    ZN_N_DENSITY      = "zn_N_density"
    ZN_O_DENSITY      = "zn_O_density"
    ZN_S_DENSITY      = "zn_S_density"
    ZN_CHED_DENSITY   = "zn_ched_density"
    ZN_SPECIFICITY_RATIO = "zn_specificity_ratio"
    AAIDX_CHAM820101_POLARIZABILITY = "aaidx_CHAM820101_polarizability"
    AAIDX_CHAM830107_CHARGE_TRANSFER = "aaidx_CHAM830107_charge_transfer"
    AAIDX_CHAM830108_CHARGE_TRANSFER_DONOR = "aaidx_CHAM830108_charge_transfer_donor"
    AAIDX_ZIMJ680103_POLARITY = "aaidx_ZIMJ680103_polarity"
    CA_LOCAL_COMPACTNESS = "ca_local_compactness"
    CHED_CA_COMPACTNESS = "ched_ca_compactness"
    CHED_CONSTELLATION_SCORE = "ched_constellation_score"


# Fixed column order within _input_feat.npy. Do not reorder.
BASE_FEATURE_ORDER: list[VertexFeature] = [
    VertexFeature.SHAPE_INDEX,
    VertexFeature.DDC,
    VertexFeature.HBOND,
    VertexFeature.CHARGE,
    VertexFeature.HPHOB,
]


# Fixed column order within _extra_input_feat.npy. Do not reorder without
# regenerating precomputed extra-feature files.
EXTRA_FEATURE_ORDER: list[VertexFeature] = [
    VertexFeature.CARBONYL_O_6A,
    VertexFeature.CARBONYL_O_8A,
    VertexFeature.CARBONYL_PAIR_8A,
    VertexFeature.BACKBONE_N_8A,
    VertexFeature.HETEROATOM_ONS_8A,
    VertexFeature.CONTACT_6A,
    VertexFeature.BFACTOR_Z_8A,
    VertexFeature.AROMATIC_8A,
    VertexFeature.NEAREST_AROMATIC,
]


ALL_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    *EXTRA_FEATURE_ORDER,
]

# Zn Lewis donor is stored as a normal channel in _input_feat.npy.
LEWIS_FEATURE_ORDER: list[VertexFeature] = [
    VertexFeature.ZN_LEWIS_DONOR,
]

ZN_SURFACE_FEATURES_V2_ORDER: list[VertexFeature] = [
    VertexFeature.ZN_LEWIS_STRICT,
    VertexFeature.ZN_N_DENSITY,
    VertexFeature.ZN_O_DENSITY,
    VertexFeature.ZN_S_DENSITY,
    VertexFeature.ZN_CHED_DENSITY,
    VertexFeature.ZN_SPECIFICITY_RATIO,
    VertexFeature.AAIDX_CHAM820101_POLARIZABILITY,
    VertexFeature.AAIDX_CHAM830107_CHARGE_TRANSFER,
    VertexFeature.AAIDX_CHAM830108_CHARGE_TRANSFER_DONOR,
    VertexFeature.AAIDX_ZIMJ680103_POLARITY,
    VertexFeature.CA_LOCAL_COMPACTNESS,
    VertexFeature.CHED_CA_COMPACTNESS,
    VertexFeature.CHED_CONSTELLATION_SCORE,
]

ALL_PLUS_LEWIS_FEATURE_ORDER: list[VertexFeature] = [
    *ALL_FEATURE_ORDER,
    *LEWIS_FEATURE_ORDER,
]

BASE_PLUS_LEWIS_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    *LEWIS_FEATURE_ORDER,
]

BASE_PLUS_ZN_V2_STRICT_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    VertexFeature.ZN_LEWIS_STRICT,
]

BASE_PLUS_ZN_V2_NOS_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    VertexFeature.ZN_N_DENSITY,
    VertexFeature.ZN_O_DENSITY,
    VertexFeature.ZN_S_DENSITY,
]

BASE_PLUS_ZN_V2_AAINDEX_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    VertexFeature.AAIDX_CHAM820101_POLARIZABILITY,
    VertexFeature.AAIDX_CHAM830107_CHARGE_TRANSFER,
    VertexFeature.AAIDX_CHAM830108_CHARGE_TRANSFER_DONOR,
    VertexFeature.AAIDX_ZIMJ680103_POLARITY,
]

BASE_PLUS_ZN_V2_CA_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    VertexFeature.CHED_CA_COMPACTNESS,
    VertexFeature.CHED_CONSTELLATION_SCORE,
]

BASE_PLUS_ZN_V2_ALL_FEATURE_ORDER: list[VertexFeature] = [
    *BASE_FEATURE_ORDER,
    *ZN_SURFACE_FEATURES_V2_ORDER,
]

# Post-ablation profile: features retained after the first ablation round.
# From base: shape_index, ddc, charge  (hbond and hphob dropped).
# From zn_v2: zn_lewis_strict, zn_N_density, zn_O_density, zn_ched_density,
#   aaidx_CHAM820101, aaidx_CHAM830108, aaidx_ZIMJ680103, ched_constellation_score.
# Dropped from zn_v2: zn_S_density, zn_specificity_ratio,
#   aaidx_CHAM830107_charge_transfer, ca_local_compactness, ched_ca_compactness.
ZN_V2_ABLATED_FEATURE_ORDER: list[VertexFeature] = [
    VertexFeature.SHAPE_INDEX,
    VertexFeature.DDC,
    VertexFeature.CHARGE,
    VertexFeature.ZN_LEWIS_STRICT,
    VertexFeature.ZN_N_DENSITY,
    VertexFeature.ZN_O_DENSITY,
    VertexFeature.ZN_CHED_DENSITY,
    VertexFeature.AAIDX_CHAM820101_POLARIZABILITY,
    VertexFeature.AAIDX_CHAM830108_CHARGE_TRANSFER_DONOR,
    VertexFeature.AAIDX_ZIMJ680103_POLARITY,
    VertexFeature.CHED_CONSTELLATION_SCORE,
]


class FeatureGroup(str, Enum):
    MASIF_BASE         = "masif_base"
    BASE               = "base"
    EXTRA              = "extra"
    NAF_CARBONYL       = "naf_carbonyl"
    NAF_HETEROATOMS    = "naf_heteroatoms"
    RIGIDITY           = "rigidity"
    AROMATIC_CONTROL   = "aromatic_control"
    STRUCTURAL_CONTEXT = "structural_context"
    ALL                = "all"
    ALL_MIN_SHAPE_INDEX = "all_min_shape_index"
    ALL_MIN_DDC         = "all_min_ddc"
    ALL_MIN_HBOND       = "all_min_hbond"
    ALL_MIN_CHARGE      = "all_min_charge"
    ALL_MIN_HPHOB       = "all_min_hphob"
    ALL_PLUS_LEWIS      = "all_plus_lewis"
    BASE_PLUS_LEWIS     = "base_plus_lewis"
    ZN_V2               = "zn_v2"
    BASE_PLUS_ZN_V2_STRICT = "base_plus_zn_v2_strict"
    BASE_PLUS_ZN_V2_NOS = "base_plus_zn_v2_nos"
    BASE_PLUS_ZN_V2_AAINDEX = "base_plus_zn_v2_aaindex"
    BASE_PLUS_ZN_V2_CA = "base_plus_zn_v2_ca"
    BASE_PLUS_ZN_V2_ALL = "base_plus_zn_v2_all"
    ZN_V2_ABLATED   = "zn_v2_ablated"


FEATURE_GROUPS: dict[FeatureGroup, frozenset[VertexFeature]] = {
    FeatureGroup.MASIF_BASE: frozenset(BASE_FEATURE_ORDER),
    FeatureGroup.BASE:       frozenset(BASE_FEATURE_ORDER),
    FeatureGroup.EXTRA:      frozenset(EXTRA_FEATURE_ORDER),
    FeatureGroup.NAF_CARBONYL: frozenset({
        *BASE_FEATURE_ORDER,
        VertexFeature.CARBONYL_O_6A,
        VertexFeature.CARBONYL_O_8A,
        VertexFeature.CARBONYL_PAIR_8A,
    }),
    FeatureGroup.NAF_HETEROATOMS: frozenset({
        *BASE_FEATURE_ORDER,
        VertexFeature.BACKBONE_N_8A,
        VertexFeature.HETEROATOM_ONS_8A,
    }),
    FeatureGroup.RIGIDITY: frozenset({
        *BASE_FEATURE_ORDER,
        VertexFeature.BFACTOR_Z_8A,
    }),
    FeatureGroup.AROMATIC_CONTROL: frozenset({
        *BASE_FEATURE_ORDER,
        VertexFeature.AROMATIC_8A,
        VertexFeature.NEAREST_AROMATIC,
    }),
    FeatureGroup.STRUCTURAL_CONTEXT: frozenset({
        *BASE_FEATURE_ORDER,
        VertexFeature.CONTACT_6A,
    }),
    FeatureGroup.ALL:        frozenset(ALL_FEATURE_ORDER),
    FeatureGroup.ALL_MIN_SHAPE_INDEX: frozenset(f for f in BASE_FEATURE_ORDER if f != VertexFeature.SHAPE_INDEX),
    FeatureGroup.ALL_MIN_DDC: frozenset(f for f in BASE_FEATURE_ORDER if f != VertexFeature.DDC),
    FeatureGroup.ALL_MIN_HBOND: frozenset(f for f in BASE_FEATURE_ORDER if f != VertexFeature.HBOND),
    FeatureGroup.ALL_MIN_CHARGE: frozenset(f for f in BASE_FEATURE_ORDER if f != VertexFeature.CHARGE),
    FeatureGroup.ALL_MIN_HPHOB: frozenset(f for f in BASE_FEATURE_ORDER if f != VertexFeature.HPHOB),
    FeatureGroup.ALL_PLUS_LEWIS: frozenset(ALL_PLUS_LEWIS_FEATURE_ORDER),
    FeatureGroup.BASE_PLUS_LEWIS: frozenset(BASE_PLUS_LEWIS_FEATURE_ORDER),
    FeatureGroup.ZN_V2: frozenset(ZN_SURFACE_FEATURES_V2_ORDER),
    FeatureGroup.BASE_PLUS_ZN_V2_STRICT: frozenset(BASE_PLUS_ZN_V2_STRICT_FEATURE_ORDER),
    FeatureGroup.BASE_PLUS_ZN_V2_NOS: frozenset(BASE_PLUS_ZN_V2_NOS_FEATURE_ORDER),
    FeatureGroup.BASE_PLUS_ZN_V2_AAINDEX: frozenset(BASE_PLUS_ZN_V2_AAINDEX_FEATURE_ORDER),
    FeatureGroup.BASE_PLUS_ZN_V2_CA: frozenset(BASE_PLUS_ZN_V2_CA_FEATURE_ORDER),
    FeatureGroup.BASE_PLUS_ZN_V2_ALL: frozenset(BASE_PLUS_ZN_V2_ALL_FEATURE_ORDER),
    FeatureGroup.ZN_V2_ABLATED: frozenset(ZN_V2_ABLATED_FEATURE_ORDER),
}


DEFAULT_FEATURE_GROUP = FeatureGroup.MASIF_BASE


_FEATURE_ALIASES = {
    "shape":                        VertexFeature.SHAPE_INDEX,
    "shapeindex":                   VertexFeature.SHAPE_INDEX,
    "si":                           VertexFeature.SHAPE_INDEX,
    "curvature":                    VertexFeature.DDC,
    "distance_dependent_curvature": VertexFeature.DDC,
    "hydrogen_bond":                VertexFeature.HBOND,
    "hbond":                        VertexFeature.HBOND,
    "electrostatics":               VertexFeature.CHARGE,
    "charge":                       VertexFeature.CHARGE,
    "hydropathy":                   VertexFeature.HPHOB,
    "hydrophobicity":               VertexFeature.HPHOB,
    "hphob":                        VertexFeature.HPHOB,
    "carbonyl_o6":                  VertexFeature.CARBONYL_O_6A,
    "carbonyl_o_6":                 VertexFeature.CARBONYL_O_6A,
    "carbonyl_o8":                  VertexFeature.CARBONYL_O_8A,
    "carbonyl_o_8":                 VertexFeature.CARBONYL_O_8A,
    "carbonyl_pair":                VertexFeature.CARBONYL_PAIR_8A,
    "backbone_n":                   VertexFeature.BACKBONE_N_8A,
    "heteroatom_ons":               VertexFeature.HETEROATOM_ONS_8A,
    "contact":                      VertexFeature.CONTACT_6A,
    "bfactor":                      VertexFeature.BFACTOR_Z_8A,
    "bfactor_z":                    VertexFeature.BFACTOR_Z_8A,
    "aromatic":                     VertexFeature.AROMATIC_8A,
    "nearest_aromatic":             VertexFeature.NEAREST_AROMATIC,
    "zn_lewis_strict":              VertexFeature.ZN_LEWIS_STRICT,
    "zn_strict":                    VertexFeature.ZN_LEWIS_STRICT,
    "zn_n_density":                 VertexFeature.ZN_N_DENSITY,
    "zn_o_density":                 VertexFeature.ZN_O_DENSITY,
    "zn_s_density":                 VertexFeature.ZN_S_DENSITY,
    "zn_ched_density":              VertexFeature.ZN_CHED_DENSITY,
    "zn_specificity_ratio":         VertexFeature.ZN_SPECIFICITY_RATIO,
    "aaindex_polarizability":       VertexFeature.AAIDX_CHAM820101_POLARIZABILITY,
    "aaindex_charge_transfer":      VertexFeature.AAIDX_CHAM830107_CHARGE_TRANSFER,
    "aaindex_charge_transfer_donor": VertexFeature.AAIDX_CHAM830108_CHARGE_TRANSFER_DONOR,
    "aaindex_polarity":             VertexFeature.AAIDX_ZIMJ680103_POLARITY,
    "ca_local_compactness":         VertexFeature.CA_LOCAL_COMPACTNESS,
    "ched_ca_compactness":          VertexFeature.CHED_CA_COMPACTNESS,
    "ched_constellation_score":     VertexFeature.CHED_CONSTELLATION_SCORE,
}


def _canonical_text(value) -> str:
    text = str(value).strip()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.lower().replace("-", "_").replace(" ", "_")


def _coerce_feature(value) -> VertexFeature:
    if isinstance(value, VertexFeature):
        return value

    key = _canonical_text(value)

    if key in _FEATURE_ALIASES:
        return _FEATURE_ALIASES[key]

    for feature in VertexFeature:
        if key == feature.value:
            return feature
        if key == feature.name.lower():
            return feature

    raise ValueError(
        f"Unknown vertex feature {value!r}. "
        f"Valid names: {[f.value for f in [*ALL_FEATURE_ORDER, *LEWIS_FEATURE_ORDER, *ZN_SURFACE_FEATURES_V2_ORDER]]}"
    )


def _coerce_feature_group(value) -> FeatureGroup:
    if isinstance(value, FeatureGroup):
        return value

    key = _canonical_text(value)
    for group in FeatureGroup:
        if key == group.value or key == group.name.lower():
            return group

    raise ValueError(
        f"Unknown feature group {value!r}. "
        f"Valid groups: {[g.value for g in FeatureGroup]}"
    )


def _features_from_group(value) -> frozenset[VertexFeature]:
    return FEATURE_GROUPS[_coerce_feature_group(value)]


def _ordered_features(requested: set[VertexFeature] | frozenset[VertexFeature]) -> list[VertexFeature]:
    # Use the canonical union order: base, extra, legacy Lewis, Zn v2.
    canonical = [*ALL_FEATURE_ORDER, *LEWIS_FEATURE_ORDER, *ZN_SURFACE_FEATURES_V2_ORDER]
    out = [f for f in canonical if f in requested]
    if not out:
        raise ValueError("Feature selection resolved to an empty feature list.")
    return out


def _list_from_spec_value(value) -> list:
    if value is None:
        return []
    if isinstance(value, (str, VertexFeature)):
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    raise TypeError(f"Feature list fields must be a string or list, got {type(value)}")


def _resolve_dict_features(spec: dict) -> list[VertexFeature]:
    mode = _canonical_text(spec.get("mode", "all"))
    group = spec.get("group", spec.get("feature_group", spec.get("scope", DEFAULT_FEATURE_GROUP)))
    base_group = set(_features_from_group(group))

    include_raw = (
        spec.get("features")
        if "features" in spec
        else spec.get("include", spec.get("only", spec.get("feature")))
    )
    exclude_raw = spec.get("exclude", spec.get("without", spec.get("drop")))

    if mode in {"all", "group", "base", "masif_base", "extra"}:
        if mode in {"base", "masif_base", "extra"}:
            selected = set(_features_from_group(mode))
        else:
            selected = set(base_group)
        selected.update(_coerce_feature(f) for f in _list_from_spec_value(include_raw))
    elif mode in {"all_except", "except", "exclude", "drop"}:
        selected = set(base_group)
        if include_raw is not None:
            selected.update(_coerce_feature(f) for f in _list_from_spec_value(include_raw))
    elif mode in {"only", "single", "custom", "manual", "subset", "include"}:
        selected = {_coerce_feature(f) for f in _list_from_spec_value(include_raw)}
    else:
        try:
            selected = set(_features_from_group(mode))
        except ValueError as exc:
            raise ValueError(
                f"Unsupported feature mode {spec.get('mode')!r}. "
                "Use one of: all, all_except, only, custom."
            ) from exc

    selected.difference_update(_coerce_feature(f) for f in _list_from_spec_value(exclude_raw))
    return _ordered_features(selected)


def resolve_features(spec=None) -> list[VertexFeature]:
    """
    Resolve a feature ablation spec into canonical feature order.

    Backward-compatible default: None resolves to the original five MaSIF
    channels. Dict specs support:
      {"mode": "all"}
      {"mode": "all_except", "exclude": [...]}
      {"mode": "only", "features": [...]}
      {"mode": "custom", "include": [...]}

    Dict specs default to group="masif_base" so existing training data keeps
    working unless extra features are explicitly requested.
    """
    if spec is None:
        return list(BASE_FEATURE_ORDER)

    if isinstance(spec, FeatureGroup):
        return _ordered_features(FEATURE_GROUPS[spec])

    if isinstance(spec, dict):
        return _resolve_dict_features(spec)

    if isinstance(spec, str):
        try:
            return _ordered_features(_features_from_group(spec))
        except ValueError:
            return [_coerce_feature(spec)]

    if isinstance(spec, (list, tuple, set, frozenset)):
        return _ordered_features({_coerce_feature(f) for f in spec})

    raise TypeError(f"Unsupported feature spec type: {type(spec)}")


def feature_names(spec=None) -> list[str]:
    return [f.value for f in resolve_features(spec)]


def feature_spec_label(spec=None) -> str:
    features = resolve_features(spec)
    names = [f.value for f in features]

    if isinstance(spec, dict):
        mode = _canonical_text(spec.get("mode", "all"))
        group = spec.get("group", spec.get("feature_group", spec.get("scope", DEFAULT_FEATURE_GROUP)))
        if mode in {"all", "group"}:
            try:
                group_value = _coerce_feature_group(group).value
                if group_value == FeatureGroup.ALL.value:
                    return "all_features"
                if group_value not in {FeatureGroup.MASIF_BASE.value, FeatureGroup.BASE.value}:
                    return group_value
            except ValueError:
                pass

    if features == BASE_FEATURE_ORDER:
        return "all_base"
    if features == ALL_FEATURE_ORDER:
        return "all_features"
    if len(features) == 1:
        return f"only_{names[0]}"

    base_set = set(BASE_FEATURE_ORDER)
    feature_set = set(features)
    missing_base = [f.value for f in BASE_FEATURE_ORDER if f not in feature_set]
    if feature_set.issubset(base_set) and len(missing_base) == 1:
        return f"all_except_{missing_base[0]}"

    return "features_" + "_".join(names)
