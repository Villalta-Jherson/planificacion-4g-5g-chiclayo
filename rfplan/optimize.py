"""Optimización RF por búsqueda local: ajusta tilt y azimut de cada sector para mejorar cobertura (RSRP ≥ −105 dBm) y SINR."""
import time
import numpy as np
from . import params as P

def objective(S, rs, R=None):
    t = S.t
    noise = 10 ** (t["noise_re"] / 10)
    return None

class Optimizer:
    def __init__(self, S):
        self.S = S
        t = S.t
        self.noise = 10 ** (t["noise_re"] / 10)
        self.o2i = t["o2i"]
        self.f = S.f_in

    def score(self, R, lin_tot):
        rs = R.max(0).astype(float)
        ls = 10 ** (rs / 10)
        intf = np.maximum(lin_tot - ls, 0) * P.LOAD
        sinr = 10 * np.log10(ls / (intf + self.noise))
        cov_o = rs >= P.RSRP_MIN
        cov_i = (rs - self.o2i) >= P.RSRP_MIN
        cov_w = np.mean((1 - self.f) * cov_o + self.f * cov_i)
        return cov_w + np.mean(sinr >= 0) + 0.5 * np.mean(sinr >= 5) + 0.002 * np.mean(np.clip(sinr, -10, 25))

    def run(self, tilt, az, passes=2, tilt_steps=(-2, -1, 1, 2), az_steps=(-10, 10), tmin=2, tmax=14, verbose=True,
            pw=None, pw_steps=(-2, -1, 1, 2), pmin=-4.0, pmax=2.0):
        S = self.S
        tilt = tilt.astype(float).copy(); az = az.astype(float).copy()
        use_pw = pw is not None
        pw = np.zeros(S.nsec) if pw is None else pw.astype(float).copy()
        R = S.rsrp_matrix(tilt, az, pw)
        lin = np.power(10.0, R / 10.0, dtype=np.float32)
        tot = lin.sum(0, dtype=np.float64)
        best = self.score(R, tot)
        hist = [best]
        t0 = time.time()
        for p in range(passes):
            improved = 0
            for s in np.random.default_rng(p).permutation(S.nsec):
                old_row, old_lin = R[s].copy(), lin[s].copy()
                cands = [(tilt[s] + d, az[s], pw[s]) for d in tilt_steps if tmin <= tilt[s] + d <= tmax]
                cands += [(tilt[s], (az[s] + d) % 360, pw[s]) for d in az_steps]
                if use_pw:
                    cands += [(tilt[s], az[s], pw[s] + d) for d in pw_steps if pmin <= pw[s] + d <= pmax]
                bs, bc, brow = best, None, None
                for tl, a, pp in cands:
                    row = S.rsrp_row(s, tl, a, pp)
                    R[s] = row
                    nl = np.power(10.0, row / 10.0, dtype=np.float32)
                    sc = self.score(R, tot - old_lin + nl)
                    if sc > bs + 1e-6:
                        bs, bc, brow, bl = sc, (tl, a, pp), row, nl
                if bc is None:
                    R[s] = old_row
                else:
                    tilt[s], az[s], pw[s] = bc
                    R[s] = brow
                    tot = tot - old_lin + bl
                    lin[s] = bl
                    best = bs; improved += 1
            hist.append(best)
            if verbose:
                print(f"  pasada {p + 1}: sectores modificados={improved}, objetivo={best:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return tilt, az, pw, hist
