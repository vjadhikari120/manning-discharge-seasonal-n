"""Cross-section hydraulics: area, wetted perimeter, hydraulic radius and top width at a water level."""

import numpy as np


def compute_apr(x, z, wse, walls=False):
    """Area, wetted perimeter, hydraulic radius and top width of the profile at water level `wse`.
    Same geometry as the original app. `walls=True` adds vertical walls when water is above a profile end.
    """
    d1 = wse - z[:-1]
    d2 = wse - z[1:]
    dx = np.diff(x)
    area = np.zeros_like(dx)
    per = np.zeros_like(dx)
    top = np.zeros_like(dx)
    both = (d1 > 0) & (d2 > 0)
    one = (d1 > 0) ^ (d2 > 0)
    if both.any():
        area[both] = (d1[both] + d2[both]) / 2 * dx[both]
        per[both] = np.hypot(dx[both], (z[1:] - z[:-1])[both])
        top[both] = dx[both]
    if one.any():
        t = d1[one] / (d1[one] - d2[one])
        left = d1[one] > 0
        seg = np.where(left, t * dx[one], (1 - t) * dx[one])
        dep = np.where(left, d1[one], d2[one])
        area[one] = dep * seg / 2
        per[one] = np.hypot(seg, dep)
        top[one] = seg
    A, P, B = float(area.sum()), float(per.sum()), float(top.sum())
    edge_left = bool(wse > z[0])
    edge_right = bool(wse > z[-1])
    if walls:
        if edge_left:
            P += wse - z[0]
        if edge_right:
            P += wse - z[-1]
    R = A / P if P > 0 else np.nan
    return dict(A=A, P=P, R=R, B=B, edge_left=edge_left, edge_right=edge_right)
