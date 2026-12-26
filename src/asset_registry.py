"""Immutable asset registry and schema contracts for the Factory Intelligence Platform.

Defines validated, read-only telemetry specifications for registered equipment types
(Electric Motors and Industrial Pumps) and provides asset-id normalization and
data-quality configuration builders without altering existing motor behavior.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
from types import MappingProxyType

import pandas as pd


@dataclass(frozen=True)
class AssetSpec:
    """Immutable, validated telemetry and quality specification for one asset class."""

    asset_type: str
    display_name: str
    id_column: str
    sensor_channels: tuple
    channel_units: MappingProxyType
    plausibility_limits: MappingProxyType
    deviation_thresholds_pct: MappingProxyType
    flatline_min_consecutive: MappingProxyType
    provisional_flatline_min_consecutive: MappingProxyType
    spike_thresholds_pct: MappingProxyType
    spike_min_absolute_delta: MappingProxyType
    default_data_path: str

    def __post_init__(self):
        if isinstance(self.sensor_channels, list):
            object.__setattr__(self, "sensor_channels", tuple(self.sensor_channels))
        for map_field in (
            "channel_units",
            "deviation_thresholds_pct",
            "flatline_min_consecutive",
            "provisional_flatline_min_consecutive",
            "spike_thresholds_pct",
            "spike_min_absolute_delta",
        ):
            raw_map = getattr(self, map_field)
            if isinstance(raw_map, dict) or isinstance(raw_map, MappingProxyType):
                object.__setattr__(self, map_field, MappingProxyType(dict(raw_map)))

        raw_limits = self.plausibility_limits
        if isinstance(raw_limits, dict) or isinstance(raw_limits, MappingProxyType):
            frozen_limits = {
                k: (tuple(v) if isinstance(v, (list, tuple)) else v)
                for k, v in raw_limits.items()
            }
            object.__setattr__(self, "plausibility_limits", MappingProxyType(frozen_limits))

        _validate_asset_spec(self)


def _freeze_mapping(mapping):
    """Return an immutable MappingProxyType copy of mapping."""
    return MappingProxyType(dict(mapping))


def _is_finite_number(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _validate_asset_spec(spec):
    """Validate an AssetSpec for completeness and numeric invariants."""
    if not isinstance(spec, AssetSpec):
        raise TypeError("spec must be an AssetSpec instance")
    for text_field in ("asset_type", "display_name", "id_column", "default_data_path"):
        val = getattr(spec, text_field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"AssetSpec.{text_field} must be a non-empty string")

    channels = spec.sensor_channels
    if not isinstance(channels, tuple) or not channels:
        raise ValueError("AssetSpec.sensor_channels must be a non-empty tuple")
    if len(set(channels)) != len(channels):
        raise ValueError("AssetSpec.sensor_channels must not contain duplicates")
    if any(not isinstance(c, str) or not c.strip() for c in channels):
        raise ValueError("AssetSpec.sensor_channels entries must be non-empty strings")

    for map_field in (
        "channel_units",
        "plausibility_limits",
        "deviation_thresholds_pct",
        "flatline_min_consecutive",
        "provisional_flatline_min_consecutive",
        "spike_thresholds_pct",
        "spike_min_absolute_delta",
    ):
        if not isinstance(getattr(spec, map_field), MappingProxyType):
            raise TypeError(f"AssetSpec.{map_field} must be an immutable MappingProxyType")

    for ch in channels:
        if ch not in spec.channel_units or not isinstance(spec.channel_units[ch], str):
            raise ValueError(f"Missing unit for channel '{ch}'")

        bounds = spec.plausibility_limits.get(ch)
        if (
            not isinstance(bounds, tuple)
            or len(bounds) != 2
            or not _is_finite_number(bounds[0])
            or not _is_finite_number(bounds[1])
            or float(bounds[0]) >= float(bounds[1])
        ):
            raise ValueError(f"Invalid plausibility_limits for channel '{ch}'")

        dev_thresh = spec.deviation_thresholds_pct.get(ch)
        if not _is_finite_number(dev_thresh) or float(dev_thresh) <= 0.0:
            raise ValueError(f"Invalid deviation_thresholds_pct for channel '{ch}'")

        flat_min = spec.flatline_min_consecutive.get(ch)
        if isinstance(flat_min, bool) or not isinstance(flat_min, int) or flat_min < 2:
            raise ValueError(f"Invalid flatline_min_consecutive for channel '{ch}'")

        prov_min = spec.provisional_flatline_min_consecutive.get(ch)
        if (
            isinstance(prov_min, bool)
            or not isinstance(prov_min, int)
            or prov_min < 2
            or prov_min >= flat_min
        ):
            raise ValueError(f"Invalid provisional_flatline_min_consecutive for channel '{ch}'")

        spike_pct = spec.spike_thresholds_pct.get(ch)
        if not _is_finite_number(spike_pct) or float(spike_pct) <= 0.0:
            raise ValueError(f"Invalid spike_thresholds_pct for channel '{ch}'")

        spike_delta = spec.spike_min_absolute_delta.get(ch)
        if not _is_finite_number(spike_delta) or float(spike_delta) < 0.0:
            raise ValueError(f"Invalid spike_min_absolute_delta for channel '{ch}'")

    return spec


MOTOR_SPEC = _validate_asset_spec(
    AssetSpec(
        asset_type="motor",
        display_name="Electric Motor",
        id_column="motor_id",
        sensor_channels=("temperature", "vibration", "rpm"),
        channel_units=_freeze_mapping(
            {
                "temperature": "°C",
                "vibration": "mm/s",
                "rpm": "RPM",
            }
        ),
        plausibility_limits=_freeze_mapping(
            {
                "temperature": (-20.0, 200.0),
                "vibration": (0.0, 50.0),
                "rpm": (0.0, 10000.0),
            }
        ),
        deviation_thresholds_pct=_freeze_mapping(
            {
                "temperature": 15.0,
                "vibration": 20.0,
                "rpm": 5.0,
            }
        ),
        flatline_min_consecutive=_freeze_mapping(
            {
                "temperature": 5,
                "vibration": 5,
                "rpm": 5,
            }
        ),
        provisional_flatline_min_consecutive=_freeze_mapping(
            {
                "temperature": 3,
                "vibration": 2,
                "rpm": 4,
            }
        ),
        spike_thresholds_pct=_freeze_mapping(
            {
                "temperature": 30.0,
                "vibration": 50.0,
                "rpm": 20.0,
            }
        ),
        spike_min_absolute_delta=_freeze_mapping(
            {
                "temperature": 15.0,
                "vibration": 1.5,
                "rpm": 150.0,
            }
        ),
        default_data_path="data/motor_sensor_data.csv",
    )
)


PUMP_SPEC = _validate_asset_spec(
    AssetSpec(
        asset_type="pump",
        display_name="Industrial Pump",
        id_column="pump_id",
        sensor_channels=(
            "flow_rate",
            "discharge_pressure",
            "suction_pressure",
            "bearing_temperature",
            "vibration",
        ),
        channel_units=_freeze_mapping(
            {
                "flow_rate": "m³/h",
                "discharge_pressure": "bar",
                "suction_pressure": "bar",
                "bearing_temperature": "°C",
                "vibration": "mm/s",
            }
        ),
        plausibility_limits=_freeze_mapping(
            {
                "flow_rate": (0.0, 500.0),
                "discharge_pressure": (0.0, 40.0),
                "suction_pressure": (-0.5, 15.0),
                "bearing_temperature": (-20.0, 180.0),
                "vibration": (0.0, 50.0),
            }
        ),
        deviation_thresholds_pct=_freeze_mapping(
            {
                "flow_rate": 20.0,
                "discharge_pressure": 15.0,
                "suction_pressure": 20.0,
                "bearing_temperature": 15.0,
                "vibration": 20.0,
            }
        ),
        flatline_min_consecutive=_freeze_mapping(
            {
                "flow_rate": 5,
                "discharge_pressure": 5,
                "suction_pressure": 5,
                "bearing_temperature": 5,
                "vibration": 5,
            }
        ),
        provisional_flatline_min_consecutive=_freeze_mapping(
            {
                "flow_rate": 3,
                "discharge_pressure": 3,
                "suction_pressure": 3,
                "bearing_temperature": 3,
                "vibration": 2,
            }
        ),
        spike_thresholds_pct=_freeze_mapping(
            {
                "flow_rate": 35.0,
                "discharge_pressure": 30.0,
                "suction_pressure": 35.0,
                "bearing_temperature": 30.0,
                "vibration": 50.0,
            }
        ),
        spike_min_absolute_delta=_freeze_mapping(
            {
                "flow_rate": 10.0,
                "discharge_pressure": 1.5,
                "suction_pressure": 0.5,
                "bearing_temperature": 15.0,
                "vibration": 1.5,
            }
        ),
        default_data_path="data/pump_sensor_data.csv",
    )
)


ASSET_REGISTRY = MappingProxyType(
    {
        "motor": MOTOR_SPEC,
        "pump": PUMP_SPEC,
    }
)


def list_registered_asset_types():
    """Return tuple of registered asset_type identifiers."""
    return tuple(ASSET_REGISTRY.keys())


def get_asset_spec(asset_type):
    """Return immutable AssetSpec for asset_type, raising ValueError if unknown."""
    if not isinstance(asset_type, str) or not asset_type.strip():
        raise ValueError("asset_type must be a non-empty string")
    key = asset_type.strip().lower()
    if key not in ASSET_REGISTRY:
        raise ValueError(
            f"Unsupported asset_type '{asset_type}'. Registered: {', '.join(ASSET_REGISTRY.keys())}"
        )
    return ASSET_REGISTRY[key]


def build_quality_config_for_asset(asset_type, overrides=None):
    """Build a mutable quality config dictionary parameterized for the given asset_type."""
    spec = get_asset_spec(asset_type)
    cfg = {
        "asset_type": spec.asset_type,
        "id_column": spec.id_column,
        "sensor_channels": list(spec.sensor_channels),
        "plausibility_limits": {ch: tuple(spec.plausibility_limits[ch]) for ch in spec.sensor_channels},
        "flatline_min_consecutive": dict(spec.flatline_min_consecutive),
        "provisional_flatline_min_consecutive": dict(spec.provisional_flatline_min_consecutive),
        "flatline_tolerance": {ch: 0.0 for ch in spec.sensor_channels},
        "provisional_flatline_tolerance": {ch: 0.0 for ch in spec.sensor_channels},
        "spike_thresholds_pct": dict(spec.spike_thresholds_pct),
        "spike_min_absolute_delta": dict(spec.spike_min_absolute_delta),
    }
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise TypeError("overrides must be a dict when provided")
        for key, val in overrides.items():
            if key in cfg and isinstance(cfg[key], dict) and isinstance(val, dict):
                cfg[key].update(deepcopy(val))
            else:
                cfg[key] = deepcopy(val)
    return cfg


def resolve_asset_id_column(df, asset_type):
    """Resolve the active identifier column in df for asset_type ('motor_id'/'pump_id' or 'asset_id')."""
    spec = get_asset_spec(asset_type)
    if not isinstance(df, pd.DataFrame):
        return spec.id_column
    if spec.id_column in df.columns:
        return spec.id_column
    if "asset_id" in df.columns:
        return "asset_id"
    return spec.id_column


def _normalize_id_value(val):
    """Normalize a scalar asset identifier to a stripped non-empty string or None."""
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    try:
        if pd.isna(val) is True:
            return None
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    return text if text else None


def normalize_asset_id_frame(df, asset_type):
    """Return a copy of df with a normalized 'asset_id' column alongside its native ID column."""
    spec = get_asset_spec(asset_type)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    work = df.copy()
    source_col = resolve_asset_id_column(work, spec.asset_type)
    if source_col not in work.columns:
        raise ValueError(
            f"Missing required asset identifier column '{spec.id_column}' (or 'asset_id') for {spec.asset_type}"
        )
    work["asset_id"] = pd.Series(
        [_normalize_id_value(v) for v in work[source_col]],
        index=work.index,
        dtype=object,
    )
    work[spec.id_column] = work["asset_id"]
    return work
