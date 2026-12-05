"""Mapas, histogramas, diagrama de flujo, tablas y exportación GIS (GeoTIFF/GeoJSON/CSV/Excel)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import ListedColormap, BoundaryNorm
from . import params as P

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def _km(zone, pts):
    return (pts[:, 0] - zone.cx) / 1000, (pts[:, 1] - zone.cy) / 1000

def map_raster(zone, vec, pts, az, site_idx, title, label, path, cmap, vmin=None, vmax=None, bounds=None, show_az=True):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    g = zone.to_grid(vec)
    if bounds is not None:
        norm = BoundaryNorm(bounds, cmap.N)
        im = ax.imshow(g, extent=zone.extent_km(), cmap=cmap, norm=norm)
    else:
        im = ax.imshow(g, extent=zone.extent_km(), cmap=cmap, vmin=vmin, vmax=vmax)
    x, y = _km(zone, pts)
    ax.plot(x, y, "k^", ms=3.5, mfc="white", mew=0.6)
    if show_az:
        L = 0.22
        for s in range(len(az)):
            si = site_idx[s]
            ax.plot([x[si], x[si] + L * np.sin(np.radians(az[s]))], [y[si], y[si] + L * np.cos(np.radians(az[s]))], "k-", lw=0.35)
    cb = fig.colorbar(im, ax=ax, shrink=0.82); cb.set_label(label)
    ax.set_title(title, fontsize=10, fontweight="bold"); ax.set_xlabel("Este (km)"); ax.set_ylabel("Norte (km)")
    ax.set_aspect("equal"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

RSRP_B = [-140, -120, -110, -105, -100, -90, -80, -70, -40]
RSRP_COL = ListedColormap(["#67001f", "#d6604d", "#f4a582", "#fddbc7", "#d1e5f0", "#92c5de", "#4393c3", "#2166ac"])
SINR_B = [-20, -5, 0, 5, 10, 15, 20, 30, 60]
SINR_COL = ListedColormap(["#67001f", "#d6604d", "#f4a582", "#fee08b", "#d9ef8b", "#91cf60", "#1a9850", "#006837"])
THR_B_4G = [0, 1, 10, 25, 50, 75, 100, 150, 400]
THR_B_5G = [0, 1, 50, 150, 300, 500, 800, 1200, 3000]

def cum_hist(ax, data, label, color, thr=None):
    s = np.sort(data)
    p = 100 * (1 - np.arange(1, len(s) + 1) / len(s))        # % del área con valor ≥ x
    ax.plot(s, p, color=color, lw=1.8, label=label)

def hist_figure(zone, kpi4, kpi5, path_prefix):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axs[0]
    cum_hist(ax, kpi4["rsrp"], "4G exterior", "#1f77b4"); cum_hist(ax, kpi4["rsrp_in"], "4G interior (O2I)", "#1f77b4")
    ax.lines[-1].set_linestyle("--")
    cum_hist(ax, kpi5["rsrp"], "5G exterior", "#d62728"); cum_hist(ax, kpi5["rsrp_in"], "5G interior (O2I)", "#d62728")
    ax.lines[-1].set_linestyle("--")
    ax.axvline(P.RSRP_MIN, color="k", lw=0.8, ls=":"); ax.text(P.RSRP_MIN + 1, 8, "−105 dBm", fontsize=8)
    ax.set_xlabel("RSRP (dBm)"); ax.set_ylabel("% del área con RSRP ≥ x"); ax.set_title("Histograma acumulado de RSRP", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axs[1]
    cum_hist(ax, kpi4["sinr"], "4G", "#1f77b4"); cum_hist(ax, kpi5["sinr"], "5G", "#d62728")
    ax.axhline(95, color="k", lw=0.8, ls=":"); ax.set_xlabel("SINR (dB)"); ax.set_ylabel("% del área con SINR ≥ x")
    ax.set_title("Histograma acumulado de SINR (exterior)", fontweight="bold"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path_prefix, dpi=150); plt.close(fig)

def pci_map(zone, pts, az, site_idx, pci, serv, title, path):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    m3 = pci[serv] % 3
    cmap = ListedColormap(["#e41a1c", "#377eb8", "#4daf4a"])
    ax.imshow(zone.to_grid(m3.astype(float)), extent=zone.extent_km(), cmap=cmap, alpha=0.75, vmin=-0.5, vmax=2.5)
    x, y = _km(zone, pts)
    ax.plot(x, y, "k^", ms=3.5, mfc="white", mew=0.6)
    ext = zone.extent_km(); ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    for s in range(len(az)):
        si = site_idx[s]; L = 0.28
        ax.text(x[si] + L * np.sin(np.radians(az[s])), y[si] + L * np.cos(np.radians(az[s])), str(pci[s]), fontsize=3.6, ha="center", va="center", clip_on=True)
    ax.set_title(title, fontsize=10, fontweight="bold"); ax.set_xlabel("Este (km)"); ax.set_ylabel("Norte (km)"); ax.set_aspect("equal")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f"PCI mod 3 = {i}") for i, c in enumerate(["#e41a1c", "#377eb8", "#4daf4a"])], loc="lower right", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)

def ta_map(zone, pts, site_ta, serv, site_idx, title, path):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    cell_ta = site_ta[site_idx]
    cmap = plt.get_cmap("Set2", int(site_ta.max()) + 1)
    ax.imshow(zone.to_grid(cell_ta[serv].astype(float)), extent=zone.extent_km(), cmap=cmap, alpha=0.8, vmin=-0.5, vmax=site_ta.max() + 0.5)
    x, y = _km(zone, pts)
    ax.plot(x, y, "k^", ms=3.5, mfc="white", mew=0.6)
    for k in range(int(site_ta.max()) + 1):
        m = site_ta == k
        ax.text(x[m].mean(), y[m].mean(), f"TA {k + 1}\n{int(m.sum())} sitios", ha="center", va="center", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round", fc="white", alpha=0.75))
    ax.set_title(title, fontsize=10, fontweight="bold"); ax.set_xlabel("Este (km)"); ax.set_ylabel("Norte (km)"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)

def clutter_map(zone, pts, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    cmap = ListedColormap(["#525252", "#969696", "#cccccc", "#c7e9b4"])
    ax.imshow(zone.to_grid(zone.clutter().astype(float)), extent=zone.extent_km(), cmap=cmap, vmin=0.5, vmax=4.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=n[1]) for c, n in zip(["#525252", "#969696", "#cccccc", "#c7e9b4"], P.CLUTTER)], fontsize=7, loc="lower right")
    ax.set_title("Clutter " + ("(capa real)" if zone.clutter_real else "(SINTÉTICO – marcador de posición)"), fontsize=10, fontweight="bold")
    ax.set_xlabel("Este (km)"); ax.set_ylabel("Norte (km)"); ax.set_aspect("equal"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

def flowchart(path):
    steps = [
        ("1. Consigna y datos de entrada", "Ciudad asignada: Chiclayo (85 km², ~600 000 hab.)\nTecnología: 4G 1800 MHz + 5G 3.5 GHz (Massive MIMO)"),
        ("2. Caracterización GIS", "Zona de cómputo · DEM · Clutter · densidad poblacional\nEstimación de demanda de tráfico"),
        ("3. Dimensionamiento teórico (Excel)", "EIRP · kTB · NF · SINR → sensibilidad → MAPL (O2I y sombra)\nCOST-231 Hata / 3GPP TR 38.901 → radio, área, N.° de sitios"),
        ("4. Proyección a 10 años", "Crecimiento de población, abonados y tráfico\nSitios por cobertura vs. capacidad"),
        ("5. Diseño en el simulador RF", "Malla de sitios · alturas · azimuts · tilts · antenas Massive MIMO\nRSRP · RSRQ · SINR · throughput"),
        ("6. Planificación de parámetros radio", "PCI (sin colisión/confusión, mod 3/mod 30)\nRaíces PRACH Zadoff-Chu + Ncs · Tracking Areas (TA/TAL)"),
        ("7. Análisis de KPIs", "Histogramas acumulados · % área RSRP ≥ −105 dBm · SINR 95%\nIdentificación de zonas débiles"),
        ("8. Optimización RF", "Tilt · potencia · azimut · densificación\nRe-simulación y comparación antes/después"),
        ("9. Resultados, informe y sustentación", "KPIs vs. metas · conclusiones · recomendaciones"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 11.2)); ax.axis("off"); ax.set_xlim(0, 10.4); ax.set_ylim(0, 10.4)
    h, gap = 0.92, 0.19
    y = 10.2
    for i, (t, d) in enumerate(steps):
        y0 = y - h
        ax.add_patch(FancyBboxPatch((0.5, y0), 9, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#D9E1F2" if i not in (7,) else "#FFF2CC", ec="#1F3864", lw=1.2))
        ax.text(5, y0 + h * 0.70, t, ha="center", va="center", fontsize=10, fontweight="bold", color="#1F3864")
        ax.text(5, y0 + h * 0.32, d, ha="center", va="center", fontsize=7.6)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y0 - gap + 0.02), xytext=(5, y0), arrowprops=dict(arrowstyle="-|>", color="#1F3864", lw=1.4))
        y = y0 - gap
    def ymid(i):
        return 10.2 - (i + 1) * h - i * gap + h / 2
    y8, y5 = ymid(7), ymid(4)
    ax.plot([9.5, 9.8, 9.8], [y8, y8, y5], color="#C00000", lw=1.3, ls="--")
    ax.annotate("", xy=(9.5, y5), xytext=(9.8, y5), arrowprops=dict(arrowstyle="-|>", color="#C00000", lw=1.3))
    ax.text(10.05, (y8 + y5) / 2, "Iterar si los KPIs no cumplen", rotation=90, va="center", ha="center", fontsize=8, color="#C00000")
    ax.set_title("Diagrama de flujo metodológico de la planificación", fontsize=11, fontweight="bold", color="#1F3864")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)

def export_geotiff(zone, vec, path):
    import rasterio
    from rasterio.transform import from_origin
    minx, miny, maxx, maxy = zone.bounds
    g = zone.to_grid(vec).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=zone.ny, width=zone.nx, count=1, dtype="float32",
                       crs=f"EPSG:{P.EPSG_UTM}", transform=from_origin(minx, maxy, zone.res, zone.res), nodata=np.nan) as dst:
        dst.write(g, 1)

def export_sites_geojson(path, rows):
    feats = [dict(type="Feature", geometry=dict(type="Point", coordinates=[r["lon"], r["lat"]]), properties={k: v for k, v in r.items() if k not in ("lat", "lon")}) for r in rows]
    json.dump(dict(type="FeatureCollection", features=feats), open(path, "w"), ensure_ascii=False)
