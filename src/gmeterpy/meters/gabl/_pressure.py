"""Keep revised barometer readings and their sources with the fitted drops."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.metrology import Quantity, magnitude_in

from gmeterpy.meters.gabl.pressure import PressureSeries, _Alignment
from gmeterpy.models import Measurement
from gmeterpy.models.atmosphere import atmospheric_pressure_correction

ATMOSPHERE = (
    atmospheric_pressure_correction,
    {"height": "height", "pressure": "pres", "barometric_factor": "baro_factor"},
)
PRESSURE = u.mmHg
FACTOR = u.uGal / PRESSURE


def drop_order(drop_ids, current, *, subset=False):
    """Map a vector's unique IDs to project order, including split projects."""
    keys = pd.Index(list(drop_ids), tupleize_cols=False)
    if not keys.is_unique or (not subset and len(keys) != len(current)):
        raise ValueError("Expected one unique ID per GABL drop")
    index = keys.get_indexer(current)
    if (index < 0).any():
        raise ValueError("Drop IDs do not match the occupation")
    return index


@dataclass(frozen=True)
class _Reading:
    values: Quantity
    ids: tuple
    alignment: _Alignment | None = None

    def aligned(self, project, column, current):
        """Check that later observation edits did not detach a calibration."""
        order = drop_order(self.ids, current, subset=True)
        if self.alignment is not None:
            self.alignment.check(project.index, order)
        values = self.values[order]
        observed = project.quantity(column).m_as(values.nominal.units)
        if not np.array_equal(observed, values.nominal.magnitude):
            raise ValueError(f"Revised {column} changed. Repeat revise_pressure().")
        return values


def _reading(value, unit, ids, order):
    if isinstance(value, Measurement):
        value = value.quantity
    if isinstance(value, u.Quantity):
        value = Quantity.exact(value)
    if not isinstance(value, Quantity):
        raise TypeError("Expected pressure inputs with physical units")
    nominal = value.nominal
    magnitude_in(nominal, unit)
    if nominal.ndim == 0:
        value = value * np.ones(len(ids))
    elif len(nominal) != len(ids):
        raise ValueError("Expected a scalar or one value per GABL drop")
    elif order is not None:
        value = value[order]
    return _Reading(value, ids)


def revise_pressure(project, pressure, baro_factor, drop_ids, max_gap):
    """Replace both inputs in one correction edit, then repeat screening."""
    if project.occupation is None or not project._drops:
        raise RuntimeError("Process a fitted occupation before revising pressure")
    if pressure is None and baro_factor is None:
        raise ValueError("Supply pressure or baro_factor")
    source, binding = project.corrections.get("c_atm", (None, {}))
    if source is not atmospheric_pressure_correction or binding != ATMOSPHERE[1]:
        raise ValueError("Expected the built-in GABL atmospheric correction")

    project._check_occupation_rows()
    ids = tuple(project.drop_results.id)
    if len(set(ids)) != len(ids) or None in ids:
        raise ValueError("Expected unique GABL drop IDs")
    external = isinstance(pressure, PressureSeries)
    if external and drop_ids is not None:
        raise ValueError("PressureSeries uses observation epochs. Omit drop_ids.")
    if not external and max_gap is not None:
        raise ValueError("max_gap requires a PressureSeries")
    order = None if drop_ids is None else drop_order(drop_ids, ids)
    updates = {}
    if external:
        values, alignment = pressure._align(project.index, max_gap)
        updates["pres"] = _Reading(values, ids, alignment)
    elif pressure is not None:
        updates["pres"] = _reading(pressure, PRESSURE, ids, order)
        if np.any(updates["pres"].values.nominal.magnitude <= 0):
            raise ValueError("Expected positive absolute pressure")
    if baro_factor is not None:
        updates["baro_factor"] = _reading(baro_factor, FACTOR, ids, order)
    if updates.keys() & project.corrections.keys():
        raise ValueError("Cannot replace a modelled pressure input")

    result = project.copy()
    supplied = {"pres": pressure, "baro_factor": baro_factor}
    with result._correction_edit() as edited:
        for column, reading in updates.items():
            nominal = reading.values.nominal
            if isinstance(supplied[column], Measurement):
                nominal = Measurement(nominal, supplied[column].metadata)
            edited._store_quantity(column, nominal)
        edited._recalculate(set(updates))
    result._pressure_revisions.update(updates)
    return result.reprocess()


def pressure_inputs(project, rows, inputs):
    """Resolve absolute pressure and admittance with each input counted once."""
    source, binding = project.corrections.get("c_atm", (None, {}))
    settings = inputs.settings
    if source is not atmospheric_pressure_correction:
        if settings.barometer is not None or settings.baro_factor is not None:
            raise ValueError(
                "Pressure inputs require the built-in atmospheric correction"
            )
        return None, None
    if binding != ATMOSPHERE[1]:
        raise ValueError("Cannot resolve the GABL pressure inputs")

    def resolve(column, name, unit):
        revision = project._pressure_revisions.get(column)
        if revision is None:
            return inputs.error(name, unit) + project.quantity(column)
        if getattr(settings, name) is not None:
            raise ValueError(f"Include {name} uncertainty in the revised input only")
        return revision.aligned(project, column, rows.id).to(unit)

    return resolve("pres", "barometer", PRESSURE), resolve(
        "baro_factor", "baro_factor", FACTOR
    )
