"""Densificación dirigida: agrega sitios de relleno (4G+5G co-localizados) donde persisten zonas débiles tras ajustar tilt/azimut."""
import time
import numpy as np
from . import params as P
from .optimize import Optimizer

AZ_SETS = [(30.0, 150.0, 270.0), (90.0, 210.0, 330.0), (0.0, 120.0, 240.0)]

def weak_weight(S4, S5, R4, R5, o4, o5):
    w = np.zeros(S4.zone.n)
    for S, R, o in ((S4, R4, o4), (S5, R5, o5)):
        rs = R.max(0).astype(float)
        lin = np.power(10.0, R / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
        ls = 10 ** (rs / 10)
        sinr = 10 * np.log10(ls / (np.maximum(lin - ls, 0) * P.LOAD + o.noise))
        w += (rs - o.o2i < P.RSRP_MIN) * 1.0 * S.f_in + (rs < P.RSRP_MIN) * 2.0 + (sinr < 0) * 1.0
    return w

def densify(zone, S4, S5, tilt4, tilt5, pw4=None, pw5=None, shadow_seed=101, max_new=16, min_gain=0.004, cell_m=250.0, ncand=10, min_dist_m=180.0, verbose=True):
    o4, o5 = Optimizer(S4), Optimizer(S5)
    R4 = S4.rsrp_matrix(tilt4, S4.az0, pw4); R5 = S5.rsrp_matrix(tilt5, S5.az0, pw5)
    tot4 = np.power(10.0, R4 / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
    tot5 = np.power(10.0, R5 / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
    base = o4.score(R4, tot4) + o5.score(R5, tot5)
    t4, t5 = float(tilt4[0]), float(tilt5[0])
    tilt4, tilt5 = tilt4.copy(), tilt5.copy()
    added = []
    t0 = time.time()
    for rnd in range(max_new):
        w = weak_weight(S4, S5, R4, R5, o4, o5)
        gx = ((zone.X - zone.X.min()) // cell_m).astype(int); gy = ((zone.Y - zone.Y.min()) // cell_m).astype(int)
        key = gx * 1000 + gy
        uk, inv = np.unique(key, return_inverse=True)
        sw = np.bincount(inv, weights=w)
        cx = np.bincount(inv, weights=w * zone.X) / np.maximum(sw, 1e-9)
        cy = np.bincount(inv, weights=w * zone.Y) / np.maximum(sw, 1e-9)
        cands = []
        for i in np.argsort(-sw):
            p = np.array([cx[i], cy[i]])
            if np.min(np.hypot(S4.pts[:, 0] - p[0], S4.pts[:, 1] - p[1])) >= min_dist_m:
                cands.append(p)
            if len(cands) >= ncand:
                break
        best = (-np.inf, None, None)
        shadow_row = np.random.default_rng(shadow_seed + rnd).normal(0, P.SIGMA_SF, zone.n).astype(np.float32)
        for p in cands:
            for azs in AZ_SETS:
                sec4 = S4.add_site(p, shadow_row, azs); sec5 = S5.add_site(p, shadow_row, azs)
                r4 = np.vstack([S4.rsrp_row(s, t4, S4.az0[s])[None] for s in sec4]); r5 = np.vstack([S5.rsrp_row(s, t5, S5.az0[s])[None] for s in sec5])
                l4 = np.power(10.0, r4 / 10.0, dtype=np.float32).sum(0, dtype=np.float64); l5 = np.power(10.0, r5 / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
                sc = o4.score(np.vstack([R4, r4]), tot4 + l4) + o5.score(np.vstack([R5, r5]), tot5 + l5)
                S4.drop_last_site(3); S5.drop_last_site(3)
                if sc > best[0]:
                    best = (sc, p, azs)
        gain = best[0] - base
        if best[1] is None or gain < min_gain:
            if verbose: print(f"  ronda {rnd + 1}: mejor ganancia {gain:.4f} < {min_gain} → se detiene", flush=True)
            break
        p, azs = best[1], best[2]
        sec4 = S4.add_site(p, shadow_row, azs); sec5 = S5.add_site(p, shadow_row, azs)
        r4 = np.vstack([S4.rsrp_row(s, t4, S4.az0[s])[None] for s in sec4]); r5 = np.vstack([S5.rsrp_row(s, t5, S5.az0[s])[None] for s in sec5])
        R4 = np.vstack([R4, r4]); R5 = np.vstack([R5, r5])
        tot4 = tot4 + np.power(10.0, r4 / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
        tot5 = tot5 + np.power(10.0, r5 / 10.0, dtype=np.float32).sum(0, dtype=np.float64)
        tilt4 = np.append(tilt4, [t4] * 3); tilt5 = np.append(tilt5, [t5] * 3)
        base = best[0]
        added.append((p.copy(), azs))
        if verbose: print(f"  ronda {rnd + 1}: nuevo sitio en ({(p[0]-zone.cx)/1000:.2f}, {(p[1]-zone.cy)/1000:.2f}) km, ganancia {gain:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return tilt4, tilt5, added
