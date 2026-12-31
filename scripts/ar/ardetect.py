"""Atmospheric-river objects in an IVT field: the geometry and direction tests of Guan and Waliser (2015, J. Geophys.
Res. Atmos. 120, 12514-12535) applied to the connected regions of IVT >= 250 kg m-1 s-1 (a fixed threshold, the AR-scale
floor, in place of their 85th-percentile one).

An object is an atmospheric river when
  - it is at least LEN_KM long (the largest great-circle distance between two of its cells) and at least RATIO times
    as long as it is wide (width = area / length);
  - its IVT is coherent: more than COHERENCE of its area flows within MAX_DEV degrees of the object's mean direction;
  - its mean transport has a poleward component of at least POLEWARD kg m-1 s-1 (which leaves out the trade-wind
    moisture flux and other mostly zonal or equatorward flows);
  - its mean transport runs along the object: within MAX_DEV degrees of the rhumb line joining its two farthest cells.

Only cells at TROPICS (20 deg N) or poleward take part. Equatorward of it IVT reaches 250 most of the time in the
trade-wind moisture flux, and a trade-wind band joined to a river would fail the coherence test and take the river
with it; a river reaching in from the tropics is judged on its part north of 20 deg N. Northern Hemisphere only
(poleward = northward). Cells are 8-connected. An object cut by the edge of the grid is judged on the part inside it,
so detect on a grid wider than the region shown.

`rivers` judges a run of 6-hourly fields together. A river flowing nearly due east sits at the poleward test's limit and
would come and go from one step to the next, so an object long enough but failing another test still counts while it
is the continuation of a river that passes them all both before and after it, no more than BRIDGE steps apart.
"""

from __future__ import annotations

import numpy as np

THRESH = 250.0
LEN_KM = 2000.0
RATIO = 2.0
COHERENCE = 0.5
MAX_DEV = 45.0
POLEWARD = 50.0
TROPICS = 20.0
BRIDGE = 8  # 6-hourly steps: two days
OVERLAP = 0.5  # share of an object lying where the river was a step away ...
RULE = "followed"  # rivers(), in the archived runs' notes; the runs before 31 Dec 2026 have none: objects()
SHIFT = 4  # ... give or take these cells (~200 km, what a river moves in 6 h)
R_KM = 6371.0
_EIGHT = np.ones((3, 3), dtype=bool)
# the grid the site finds rivers on: the ensembles' members are read on it and the models sampled onto it; it covers
# the regions the maps show (20 N is the floor in the south)
LAT = np.arange(12.0, 66.001, 0.5)
LON = np.arange(130.0, 300.001, 0.5)


def _chord_km(lat, lon):
    """The largest great-circle distance (km) between the given points, and the two points' indices."""
    from scipy.spatial import ConvexHull, QhullError

    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)
    if len(xyz) > 3:
        try:  # the farthest pair lies on the hull of the points (in a local plane, where the grid is near-flat)
            x = R_KM * np.cos(la) * (lo - lo.mean())
            y = R_KM * (la - la.mean())
            idx = ConvexHull(np.stack([x, y], axis=1)).vertices
        except QhullError:  # all in a line
            idx = np.arange(len(xyz))
    else:
        idx = np.arange(len(xyz))
    p = xyz[idx]
    d = R_KM * np.arccos(np.clip(p @ p.T, -1.0, 1.0))
    i, j = np.unravel_index(np.argmax(d), d.shape)
    return float(d[i, j]), int(idx[i]), int(idx[j])


def _rhumb(lat1, lon1, lat2, lon2):
    """The rhumb-line bearing (radians from north, clockwise) from point 1 to point 2: the line's direction on a
    latitude-longitude map. (A great circle's initial bearing turns tens of degrees off east over a long zonal band.)"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dpsi = np.log(np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2))
    return np.arctan2(np.radians(lon2 - lon1), dpsi)


def _judge(ivt, ue, un, lat, lon):
    """One field's objects: their labels (lat, lon), and by label whether each is a river and whether it is as long as
    one; and the objects measured (dict: n cells, length_km, width_km, coherence, poleward, deviation, ar)."""
    from scipy import ndimage

    lab, n = ndimage.label((ivt >= THRESH) & (np.asarray(lat)[:, None] >= TROPICS), structure=_EIGHT)
    keep, long = np.zeros((2, n + 1), dtype=bool)
    out = []
    dlat, dlon = abs(float(lat[1] - lat[0])), abs(float(lon[1] - lon[0]))
    cosl = np.cos(np.radians(lat))
    area = (R_KM * np.radians(dlat)) * (R_KM * np.radians(dlon)) * cosl  # km2 per cell, by latitude
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        # a box less than LEN_KM across cannot hold an object that long: skip it without measuring
        la0, la1 = lat[sl[0].start], lat[sl[0].stop - 1]
        lo0, lo1 = lon[sl[1].start], lon[sl[1].stop - 1]
        box = R_KM * np.radians(np.hypot(la1 - la0, (lo1 - lo0) * np.cos(np.radians(min(abs(la0), abs(la1))))))
        if box + R_KM * np.radians(dlat) < LEN_KM:
            continue
        sub = lab[sl] == k
        ii, jj = np.nonzero(sub)
        plat, plon = lat[sl[0]][ii], lon[sl[1]][jj]
        w = area[sl[0]][ii]
        e, nn = ue[sl][sub], un[sl][sub]
        length, a, b = _chord_km(plat, plon)
        length += R_KM * np.radians(dlat)  # the chord joins cell centres: add a cell for the ends
        width = float(w.sum()) / length
        me, mn = float((w * e).sum() / w.sum()), float((w * nn).sum() / w.sum())
        mdir = np.arctan2(me, mn)  # bearing of the mean transport
        dev = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(e, nn) - mdir)))))
        coh = float(w[dev <= MAX_DEV].sum() / w.sum())
        axis = _rhumb(plat[a], plon[a], plat[b], plon[b])
        along = np.degrees(np.abs(np.angle(np.exp(1j * (axis - mdir)))))
        along = min(along, 180.0 - along)  # the axis has no sense: compare with either way along it
        ok = length >= LEN_KM and length >= RATIO * width and coh > COHERENCE and mn >= POLEWARD and along <= MAX_DEV
        keep[k], long[k] = ok, length >= LEN_KM
        out.append(
            dict(
                n=int(sub.sum()),
                length_km=round(length),
                width_km=round(width),
                coherence=round(coh, 2),
                poleward=round(mn),
                deviation=round(along),
                ar=bool(ok),
            )
        )
    return lab, keep, long, out


def objects(ivt, ue, un, lat, lon, info=False):
    """ivt, ue, un: (lat, lon) IVT magnitude and its east/north components; lat, lon: 1-D, degrees, a regular grid.
    Returns the boolean mask of the cells in AR objects, each field on its own, and with info=True also _judge's list."""
    lab, keep, _, out = _judge(ivt, ue, un, lat, lon)
    return (keep[lab], out) if info else keep[lab]


def rivers(ivt, ue, un, lat, lon):
    """objects() for successive 6-hourly fields (step, lat, lon), with a river's short lapses filled (see above)."""
    from scipy.ndimage import binary_dilation

    judged = [_judge(*f, lat, lon)[:3] for f in zip(ivt, ue, un)]
    far = BRIDGE + 1

    def since(order):
        """By step and label: how many steps back along `order` the object last passed every test (0: it does now)."""
        ages, before = {}, None
        for k in order:
            lab, keep, long = judged[k]
            age = np.where(keep, 0, far)
            if before is not None:
                for o in np.flatnonzero(long & ~keep):
                    cells_ = lab == o
                    # the youngest river an object continues: those of each age or less, together
                    for a in range(BRIDGE - 1):
                        was = binary_dilation(before <= a, structure=_EIGHT, iterations=SHIFT)
                        if was[cells_].mean() >= OVERLAP:
                            age[o] = a + 1
                            break
            ages[k], before = age, age[lab]
        return ages

    if all((keep | ~long).all() for _, keep, long in judged):  # nothing to fill
        return np.stack([keep[lab] for lab, keep, _ in judged])
    steps = range(len(judged))
    fore, back = since(steps), since(reversed(steps))
    return np.stack([(judged[k][1] | (fore[k] + back[k] <= BRIDGE))[judged[k][0]] for k in steps])


def near(mask):
    """The cells in a river or next to one (one cell of the detection grid, ~50 km), from objects' masks with any
    leading axes (..., lat, lon). A coastal point is in a river when its nearest cell here is: the same rule for every
    model, ensemble member and ERA5, whatever grid its IVT came on."""
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, structure=np.ones((1,) * (mask.ndim - 2) + (3, 3), dtype=bool))


def cells(lats, lons):
    """The detection grid's (row, column) indices nearest the given points."""
    i = [int(np.argmin(np.abs(LAT - la))) for la in np.atleast_1d(lats)]
    j = [int(np.argmin(np.abs(LON - lo % 360.0))) for lo in np.atleast_1d(lons)]
    return np.array(i), np.array(j)
