"""Paired differences between two reductions of the same fitted GABL drops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

import gmeterpy.units as u
from gmeterpy.uncertainty import Quantity, UncertaintyBudget

if TYPE_CHECKING:
    from gmeterpy.meters.gabl.uncertainty import GABLEstimate


@dataclass(frozen=True)
class GABLComparison:
    """Change in downward gravity from a baseline to a revised solution.

    Parameters
    ----------
    before, after : GABLEstimate
        Two estimates from the same fitted drops. Their accepted subsets,
        group weights, calibrations and reference heights may differ.

    Raises
    ------
    ValueError
        If fit identities, input drop sets, stations or declared local
        height datums do not match.

    Notes
    -----
    Each estimate conditions on its own observed selection and weights.
    Changes due to screening are reflected in the nominal difference.
    The uncertainty excludes repeated selection under perturbed inputs.
    Comparing two heights includes the physical change between those levels.
    """

    before: GABLEstimate
    after: GABLEstimate

    def __post_init__(self):
        first, last = self.before, self.after
        if first._source_id != last._source_id or set(first.input_ids) != set(
            last.input_ids
        ):
            raise ValueError("Compare reductions of the same fitted GABL drops")
        if first.station != last.station:
            raise ValueError("GABL stations differ")
        if (
            first.height_datum is not None
            and last.height_datum is not None
            and first.height_datum != last.height_datum
        ):
            raise ValueError("GABL height datums differ")

    @property
    def gravity(self) -> Quantity:
        """Revised minus baseline gravity in µGal, retaining shared sources."""
        return self.after.gravity - self.before.gravity

    @property
    def uncertainty_budget(self) -> UncertaintyBudget:
        """Signed contributions to the difference, with common paths combined."""
        return self.gravity.uncertainty

    @property
    def drop_changes(self) -> pd.DataFrame:
        """Trace changes in gravity, acceptance and weight by original drop ID.

        Returns
        -------
        pandas.DataFrame
            Detached rows in baseline input order, including exclusions.
            For drops retained on both sides, ``value_effect`` is the
            gravity change times the revised weight. The ``weight_effect``
            is the weight change times the original gravity relative to the
            baseline occupation mean. A newly accepted drop uses its revised
            gravity instead. An entry or exit contributes only to the weight
            effect. Both effects and their sum ``change`` are in µGal.

        Notes
        -----
        Both sets of weights sum to one. Centering on the baseline avoids
        large opposing contributions from absolute gravity. The sum of
        ``change`` reproduces the nominal difference up to rounding of the
        two occupation means.
        """

        def accepted(result):
            return dict(
                zip(
                    result.drop_ids,
                    result.drop_gravity.nominal.to_value(u.uGal),
                    strict=True,
                )
            )

        original = accepted(self.before)
        revised = accepted(self.after)
        weights = dict(zip(self.after.input_ids, self.after.weights, strict=True))
        reference = self.before.gravity.nominal.to_value(u.uGal)
        rows = []
        for key, initial in zip(
            self.before.input_ids, self.before.weights, strict=True
        ):
            final = weights[key]
            # No gravity is required from an excluded row on either side.
            start = original.get(key, revised.get(key, reference))
            end = revised.get(key, start)
            value = final * (end - start)
            weight = (final - initial) * (start - reference)
            rows.append(
                (
                    key,
                    key in original,
                    key in revised,
                    initial,
                    final,
                    value,
                    weight,
                    value + weight,
                )
            )
        return pd.DataFrame(
            rows,
            columns=[
                "id",
                "accepted_before",
                "accepted_after",
                "weight_before",
                "weight_after",
                "value_effect",
                "weight_effect",
                "change",
            ],
        )
