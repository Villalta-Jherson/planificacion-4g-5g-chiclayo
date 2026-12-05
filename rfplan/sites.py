"""Ubicación de sitios en malla hexagonal ajustada para obtener N sitios dentro de la zona."""
import numpy as np
from . import params as P

def hex_lattice(zone, isd, ox, oy):
    minx, miny, maxx, maxy = zone.bounds
    dy = isd * np.sqrt(3) / 2
    rows = int((maxy - miny) / dy) + 3
    cols = int((maxx - minx) / isd) + 3
    pts = []
    for j in range(-1, rows):
        for i in range(-1, cols):
            x = minx + ox + i * isd + (isd / 2 if j % 2 else 0)
            y = miny + oy + j * dy
            pts.append((x, y))
    pts = np.array(pts)
    m = (pts[:, 0] >= minx) & (pts[:, 0] <= maxx) & (pts[:, 1] >= miny) & (pts[:, 1] <= maxy)
    pts = pts[m]
    if zone.poly is not None:
        from shapely import contains_xy
        pts = pts[contains_xy(zone.poly, pts[:, 0], pts[:, 1])]
    return pts

def place_sites(zone, n_target):
    """Busca ISD y desfase de la malla hexagonal para obtener n_target sitios (±0) dentro de la zona."""
    isd0 = np.sqrt(2 * zone.area_km2 * 1e6 / (np.sqrt(3) * n_target))
    best = None
    for k in np.linspace(0.85, 1.15, 121):
        isd = isd0 * k
        for fx in (0.25, 0.5, 0.75):
            for fy in (0.25, 0.5, 0.75):
                pts = hex_lattice(zone, isd, fx * isd, fy * isd * np.sqrt(3) / 2)
                err = abs(len(pts) - n_target)
                # preferir malla que deje el mismo margen a los bordes (simetría)
                if best is None or err < best[0] or (err == best[0] and abs(k - 1) < abs(best[3] - 1)):
                    best = (err, pts, isd, k)
        if best[0] == 0 and abs(best[3] - 1) < 0.02:
            break
    err, pts, isd, k = best
    while len(pts) > n_target:                          # quitar los sitios de esquina más alejados del centro
        d = np.hypot(pts[:, 0] - zone.cx, pts[:, 1] - zone.cy)
        pts = np.delete(pts, int(np.argmax(d)), axis=0)
    order = np.lexsort((pts[:, 0], -pts[:, 1]))        # norte→sur, oeste→este
    pts = pts[order]
    return pts, isd

def sectors_from_sites(pts, azimuths=(30.0, 150.0, 270.0)):
    """Devuelve vectores por sector: índice de sitio, azimut."""
    site_idx = np.repeat(np.arange(len(pts)), len(azimuths))
    az = np.tile(np.array(azimuths), len(pts))
    sec_in_site = np.tile(np.arange(len(azimuths)), len(pts))
    return site_idx, az, sec_in_site
