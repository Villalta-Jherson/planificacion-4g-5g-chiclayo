"""Motor de simulación RF: RSRP, RSRQ, SINR y tasa pico DL para 4G y 5G sobre una grilla (equivalente simplificado a Atoll)."""
import numpy as np
from . import params as P

def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0

def pl_cost231(d_km, t):
    f = t["fc_mhz"]; hb = t["hbs"]
    a = (1.1 * np.log10(f) - 0.7) * P.UE_H - (1.56 * np.log10(f) - 0.8)
    A = 46.3 + 33.9 * np.log10(f) - 13.82 * np.log10(hb) - a + t["c_corr"]
    B = 44.9 - 6.55 * np.log10(hb)
    pl = A + B * np.log10(d_km)
    fspl = 32.45 + 20 * np.log10(f) + 20 * np.log10(d_km)
    return np.maximum(pl, fspl)

def pl_uma(d2d_m, t, h_extra=0.0):
    f = t["fc_mhz"] / 1000; hb = t["hbs"] + h_extra
    d3 = np.sqrt(d2d_m ** 2 + (hb - P.UE_H) ** 2)
    nlos = 13.54 + 39.08 * np.log10(d3) + 20 * np.log10(f) - 0.6 * (P.UE_H - 1.5)
    dbp = 4 * (hb - 1.0) * (P.UE_H - 1.0) * f * 1e9 / 3e8
    los = np.where(d2d_m <= dbp, 28.0 + 22 * np.log10(d3) + 20 * np.log10(f),
                   28.0 + 40 * np.log10(d3) + 20 * np.log10(f) - 9 * np.log10(dbp ** 2 + (hb - P.UE_H) ** 2))
    return np.maximum(los, nlos)          # 38.901: PL = max(PL_LOS, PL_NLOS')

def knife_edge(zone, p, h_abs, lam, npnt=16):
    """Pérdida por difracción (ITU-R P.526, un solo obstáculo dominante) usando el perfil del DEM."""
    X, Y = zone.X, zone.Y
    minx, miny, maxx, maxy = zone.bounds
    t = np.linspace(0.06, 0.94, npnt)[None, :]
    px = p[0] + (X[:, None] - p[0]) * t
    py = p[1] + (Y[:, None] - p[1]) * t
    ix = np.clip(((px - minx) / zone.res).astype(int), 0, zone.nx - 1)
    iy = np.clip(((maxy - py) / zone.res).astype(int), 0, zone.ny - 1)
    z = zone.dem2d[iy, ix]
    d = np.maximum(np.hypot(X - p[0], Y - p[1]), 1.0)[:, None]
    zr = zone.dem()[:, None] + P.UE_H
    line = h_abs + (zr - h_abs) * t
    h = z - line
    d1, d2 = t * d, (1 - t) * d
    nu = (h * np.sqrt(2 * d / (lam * d1 * d2))).max(axis=1)
    loss = np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1), 0.0)
    return np.maximum(loss, 0.0)

def shadow_field(ns, n, seed=11):
    """Sombreado log-normal σ=6 dB por sitio y bin (a 50 m de resolución, decorrelación ≈ 40 m)."""
    return np.random.default_rng(seed).normal(0.0, P.SIGMA_SF, (ns, n)).astype(np.float32)

class Sim:
    def __init__(self, zone, pts, tech, site_idx, az, shadow=None):
        self.zone, self.tech, self.t = zone, tech, P.TECH[tech]
        self.pts = np.asarray(pts, float)
        self.site_idx = np.asarray(site_idx)
        self.az0 = np.asarray(az, float)
        cl = zone.clutter()
        col = 2 if tech == "4G" else 3
        self.delta = np.array([c[col] for c in P.CLUTTER])[cl - 1]
        self.f_in = np.array([c[4] for c in P.CLUTTER])[cl - 1]
        arrs = [self._site_arrays(p, shadow[i] if shadow is not None else None) for i, p in enumerate(self.pts)]
        self.loss = np.vstack([a[0] for a in arrs]).astype(np.float32)
        self.bearing = np.vstack([a[1] for a in arrs]).astype(np.float32)
        self.theta = np.vstack([a[2] for a in arrs]).astype(np.float32)
        self.site_z = np.array([a[3] for a in arrs])
        self.nsec = len(self.site_idx)

    def _site_arrays(self, p, shadow_row=None):
        zone, t = self.zone, self.t
        dx = zone.X - p[0]; dy = zone.Y - p[1]
        d2 = np.maximum(np.hypot(dx, dy), 10.0)
        bearing = np.degrees(np.arctan2(dx, dy)) % 360
        iy = int(np.clip((zone.bounds[3] - p[1]) / zone.res, 0, zone.ny - 1)); ix = int(np.clip((p[0] - zone.bounds[0]) / zone.res, 0, zone.nx - 1))
        zs = float(zone.dem2d[iy, ix])
        h_eff = np.maximum(t["hbs"] + zs - zone.dem() - P.UE_H, 5.0)
        theta = np.degrees(np.arctan2(h_eff, d2))
        pl = pl_cost231(d2 / 1000.0, t) if self.tech == "4G" else pl_uma(d2, t)
        loss = pl + self.delta
        if zone.dem_real:
            loss = loss + knife_edge(zone, p, t["hbs"] + zs, 3e8 / (t["fc_mhz"] * 1e6))
        if shadow_row is not None:
            loss = loss + shadow_row
        return loss, bearing, theta, zs

    def add_site(self, p, shadow_row, azs):
        """Agrega un sitio nuevo (3 sectores) y devuelve los índices de sus sectores."""
        l, b, th, zs = self._site_arrays(p, shadow_row)
        self.loss = np.vstack([self.loss, l[None].astype(np.float32)])
        self.bearing = np.vstack([self.bearing, b[None].astype(np.float32)])
        self.theta = np.vstack([self.theta, th[None].astype(np.float32)])
        self.site_z = np.append(self.site_z, zs)
        self.pts = np.vstack([self.pts, p[None]])
        si = len(self.pts) - 1
        first = self.nsec
        self.site_idx = np.append(self.site_idx, [si] * len(azs))
        self.az0 = np.append(self.az0, azs)
        self.nsec += len(azs)
        return list(range(first, self.nsec))

    def drop_last_site(self, nsec_added):
        self.loss, self.bearing, self.theta = self.loss[:-1], self.bearing[:-1], self.theta[:-1]
        self.site_z = self.site_z[:-1]; self.pts = self.pts[:-1]
        self.site_idx = self.site_idx[:-nsec_added]; self.az0 = self.az0[:-nsec_added]
        self.nsec -= nsec_added

    # --- diagrama de antena 3GPP TR 38.901 Tabla 7.3-1 (sectorial) ---
    def pattern_att(self, s_idx, tilt, az):
        si = self.site_idx[s_idx]
        dphi = wrap180(self.bearing[si] - az)
        dth = self.theta[si] - tilt
        a = np.minimum(np.minimum(12 * (dphi / self.t["hbw"]) ** 2, 30.0) + np.minimum(12 * (dth / self.t["vbw"]) ** 2, 30.0), 30.0)
        return a

    def rsrp_row(self, s, tilt, az, pw=0.0):
        si = self.site_idx[s]
        return (self.t["eirp_re"] + P.UE_NET_GAIN + pw - self.pattern_att(s, tilt, az) - self.loss[si]).astype(np.float32)

    def rsrp_matrix(self, tilt, az=None, pw=None):
        az = self.az0 if az is None else az
        pw = np.zeros(self.nsec) if pw is None else pw
        R = np.empty((self.nsec, self.zone.n), np.float32)
        for s in range(self.nsec):
            R[s] = self.rsrp_row(s, tilt[s], az[s], pw[s])
        return R

    def kpis(self, R):
        t = self.t
        serv = R.argmax(0)
        rs = R.max(0).astype(float)
        lin = np.power(10.0, R / 10.0, dtype=np.float32)
        tot = lin.sum(0, dtype=np.float64)
        ls = 10 ** (rs / 10)
        noise = 10 ** (t["noise_re"] / 10)
        intf = np.maximum(tot - ls, 0) * P.LOAD
        sinr = 10 * np.log10(ls / (intf + noise))
        rssi_rb = 12 * (P.LOAD * tot + noise)
        rsrq = 10 * np.log10(10 ** (rs / 10) / rssi_rb)
        a = 10 ** (-t["o2i"] / 10)
        sinr_in = 10 * np.log10(ls * a / (intf * a + noise))
        extra = t["bf_tr"] - t["bf_bc"]
        thr = self.throughput(sinr + extra)
        thr_in = self.throughput(sinr_in + extra)
        return dict(serv=serv, rsrp=rs, rsrp_in=rs - t["o2i"], sinr=sinr, sinr_in=sinr_in, rsrq=rsrq, thr=thr, thr_in=thr_in)

    def throughput(self, sinr_db):
        t = self.t
        se = np.minimum(0.75 * np.log2(1 + 10 ** (sinr_db / 10)), 4.5)
        layers = np.clip(1 + np.floor(np.maximum(sinr_db, 0) / 6), 1, t["layers"])
        thr = se * t["prb"] * t["re_data_ms"] * layers / 1000.0
        return np.where(sinr_db >= -5.1, thr, 0.0)

    def summary(self, k):
        thr = P.RSRP_MIN
        f = self.f_in
        w = lambda a, b: float(np.mean((1 - f) * a + f * b))
        cov_o = k["rsrp"] >= thr
        cov_i = k["rsrp_in"] >= thr
        return dict(
            area_rsrp_out=float(cov_o.mean()), area_rsrp_in=float(cov_i.mean()), area_rsrp_weighted=w(cov_o, cov_i),
            rsrp_p5=float(np.percentile(k["rsrp"], 5)), rsrp_mean=float(k["rsrp"].mean()),
            sinr_p5=float(np.percentile(k["sinr"], 5)), sinr_p50=float(np.percentile(k["sinr"], 50)),
            sinr_ge0=float((k["sinr"] >= 0).mean()), sinr_ge5=float((k["sinr"] >= 5).mean()),
            sinr_in_ge0=float((k["sinr_in"] >= 0).mean()),
            rsrq_mean=float(k["rsrq"].mean()), thr_mean=float(k["thr"].mean()), thr_p5=float(np.percentile(k["thr"], 5)),
            thr_in_mean=float(k["thr_in"].mean()))

def initial_tilt(isd_m, tech, n):
    t = P.TECH[tech]
    r_eq = isd_m / np.sqrt(3)
    tilt = np.degrees(np.arctan((t["hbs"] - P.UE_H) / r_eq)) + 0.3 * t["vbw"]
    tilt = float(np.clip(np.round(tilt), t["tilt0_min"], t["tilt0_max"]))
    return np.full(n, tilt)
