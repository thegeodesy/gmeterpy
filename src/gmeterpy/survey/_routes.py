"""Review horizontal station geometry independently of gravity grouping."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import pandas as pd
from thegeodesy import u
from thegeodesy.geometry import GeodesicPath, inverse_geodesic

from .marks import _survey_marks


def _coordinates(survey, marks, epoch):
    chosen = _survey_marks(marks, survey.points)
    rows = []
    for label, mark in chosen.items():
        site = mark.solution.at(epoch)
        p = site.position
        # Propagate the station before taking nominal coordinates. The
        # angular Jacobian at a pole is singular even when distance exists.
        lat, lon, _ = replace(p, xyz=p.xyz.nominal).geodetic
        rows.append(
            (
                label,
                site.id,
                lat.nominal.m_as(u.deg).item(),
                lon.nominal.m_as(u.deg).item(),
                not p.xyz.nominal.magnitude[:2].any(),
            )
        )
    points = pd.DataFrame(
        rows, columns=["point", "mark", "latitude_deg", "longitude_deg", "pole"]
    ).set_index("point")
    points.attrs.update(ellipsoid=p.ellipsoid, frame=p.frame, coordinate_epoch=epoch)
    return points


def _bearings(legs, start, end):
    return (
        np.where(start.pole.to_numpy(), np.nan, legs.azimuth.m_as(u.deg)),
        np.where(end.pole.to_numpy(), np.nan, legs.back_azimuth.m_as(u.deg)),
    )


def route_geometry(survey, marks, epoch):
    points = _coordinates(survey, marks, epoch)
    tables = []
    for key, rows in survey.setups.groupby("traverse", sort=False):
        obs = survey[key].readings
        codes = obs.table.sort_values("number").groupby("setup").sid.agg(tuple)
        visits = points.loc[rows.point]
        n = len(rows)
        distance = np.zeros(n)
        cumulative = np.zeros(n)
        az = np.full(n, np.nan)
        back = np.full(n, np.nan)
        if n > 1:
            path = GeodesicPath(
                visits.latitude_deg.to_numpy() * u.deg,
                visits.longitude_deg.to_numpy() * u.deg,
                ellipsoid=points.attrs["ellipsoid"],
            )
            distance[1:] = path.legs.distance.m_as(u.m)
            cumulative = path.cumulative_distance.m_as(u.m)
            az[1:], back[1:] = _bearings(path.legs, visits.iloc[:-1], visits.iloc[1:])
        tables.append(
            rows.assign(
                original_codes=rows.setup.map(codes),
                assignment_reason=obs.assignments[-1].reason,
                mark=visits.mark.to_numpy(),
                latitude_deg=visits.latitude_deg.to_numpy(),
                longitude_deg=visits.longitude_deg.to_numpy(),
                distance_m=distance,
                azimuth_deg=az,
                back_azimuth_deg=back,
                cumulative_m=cumulative,
            )
        )
    result = pd.concat(tables, ignore_index=True)
    result.attrs.update(points.attrs)
    return result


def station_separations(survey, marks, epoch):
    points = _coordinates(survey, marks, epoch)
    pairs = pd.DataFrame(combinations(points.index, 2), columns=["start", "end"])
    start, end = (points.loc[pairs[k]] for k in ("start", "end"))
    pairs["start_mark"] = start.mark.to_numpy()
    pairs["end_mark"] = end.mark.to_numpy()
    if len(pairs):
        legs = inverse_geodesic(
            start.latitude_deg.to_numpy() * u.deg,
            start.longitude_deg.to_numpy() * u.deg,
            end.latitude_deg.to_numpy() * u.deg,
            end.longitude_deg.to_numpy() * u.deg,
            ellipsoid=points.attrs["ellipsoid"],
        )
        pairs["distance_m"] = legs.distance.m_as(u.m)
        pairs["azimuth_deg"], pairs["back_azimuth_deg"] = _bearings(legs, start, end)
    else:
        pairs[["distance_m", "azimuth_deg", "back_azimuth_deg"]] = np.nan
    pairs.attrs.update(points.attrs)
    return pairs
