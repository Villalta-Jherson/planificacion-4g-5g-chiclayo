"""Pipeline completo: sitios → simulación inicial → optimización → plan de parámetros radio → mapas/tablas/GIS."""
import sys, os, time, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rfplan import params as P, geo, sites, sim, radioplan as rp, report as rep
from rfplan.optimize import Optimizer
from rfplan.densify import densify
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

ap = argparse.ArgumentParser()
ap.add_argument("--excel", default="Link_Budget_Chiclayo_4G_5G.xlsx")
ap.add_argument("--out", default="salida")
ap.add_argument("--polygon"); ap.add_argument("--dem"); ap.add_argument("--clutter")
ap.add_argument("--nsites", type=int)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
OUT = lambda f: os.path.join(a.out, f)
t0 = time.time()
log = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)

# ---- 0) coherencia con el Excel
chk = P.check_excel(a.excel)
for tech, (rpy, rxl) in chk.items():
    log(f"Radio RSRP {tech}: Python={rpy:.4f} km | Excel={rxl:.4f} km | diferencia={abs(rpy - rxl):.2e}")
wb = openpyxl.load_workbook(a.excel, data_only=True)
N = a.nsites or int(wb["Resumen"]["B24"].value)

# ---- 1) zona, capas y sitios
zone = geo.Zone(a.polygon)
if a.dem: zone.load_dem(a.dem)
if a.clutter: zone.load_clutter(a.clutter)
layers = f"DEM={'real' if zone.dem_real else 'plano 30 m (marcador)'} | clutter={'real' if zone.clutter_real else 'sintético (marcador)'}"
log("Capas:", layers, "| bins:", zone.n, "| área:", round(zone.area_km2, 2), "km²")
pts, isd = sites.place_sites(zone, N)
site_idx, az0, _ = sites.sectors_from_sites(pts)
log(f"Sitios: {len(pts)} | ISD={isd:.0f} m | sectores={len(site_idx)}")
shadow = sim.shadow_field(len(pts), zone.n)
S = {t: sim.Sim(zone, pts, t, site_idx, az0, shadow=shadow) for t in ("4G", "5G")}

# ---- 2) simulación inicial y optimización
state = {}
for tech in ("4G", "5G"):
    s = S[tech]
    tilt0 = sim.initial_tilt(isd, tech, s.nsec)
    k0 = s.kpis(s.rsrp_matrix(tilt0, az0)); sm0 = s.summary(k0)
    log(f"{tech} ANTES: RSRP_out={sm0['area_rsrp_out']:.3f} in={sm0['area_rsrp_in']:.3f} SINR≥0={sm0['sinr_ge0']:.3f}")
    tl, az1, pw1, hist = Optimizer(s).run(tilt0, az0, passes=2, verbose=True, pw=np.zeros(s.nsec))
    s.az0 = az1
    k1 = s.kpis(s.rsrp_matrix(tl, az1, pw1)); sm1 = s.summary(k1)
    log(f"{tech} DESPUÉS: RSRP_out={sm1['area_rsrp_out']:.3f} in={sm1['area_rsrp_in']:.3f} SINR≥0={sm1['sinr_ge0']:.3f}")
    state[tech] = dict(tilt0=tilt0, k0=k0, sm0=sm0, tilt=tl, az=az1, pw=pw1, k=k1, sm=sm1)

# ---- 2c) validación con otras realizaciones de sombreado (la optimización usó una sola realización, semilla 11)
valid = {}
for seed_ in (21, 22, 23):
    sh2 = sim.shadow_field(len(pts), zone.n, seed=seed_)
    for tech in ("4G", "5G"):
        sv = sim.Sim(zone, pts, tech, site_idx, state[tech]["az"], shadow=sh2)
        kv = sv.kpis(sv.rsrp_matrix(state[tech]["tilt"], state[tech]["az"], state[tech]["pw"]))
        valid.setdefault(tech, []).append(sv.summary(kv))
log("Validación con otras semillas de sombreado:", {t: [(round(v["area_rsrp_out"], 3), round(v["sinr_ge0"], 3)) for v in vs] for t, vs in valid.items()})

# ---- 2b) escenario de densificación (solo evaluación; no modifica la red de 179 sitios)
import copy
S4d = sim.Sim(zone, pts, "4G", site_idx, state["4G"]["az"], shadow=shadow); S5d = sim.Sim(zone, pts, "5G", site_idx, state["5G"]["az"], shadow=shadow)
t4d, t5d, added = densify(zone, S4d, S5d, state["4G"]["tilt"], state["5G"]["tilt"], pw4=state["4G"]["pw"], pw5=state["5G"]["pw"], max_new=12, min_gain=-1.0, ncand=8, verbose=False)
dens = {}
for tech, Sd, td in (("4G", S4d, t4d), ("5G", S5d, t5d)):
    pwd = np.append(state[tech]["pw"], np.zeros(3 * len(added)))
    dens[tech] = Sd.summary(Sd.kpis(Sd.rsrp_matrix(td, Sd.az0, pwd)))
log("Densificación evaluada (+12 sitios):", {t: (round(d["area_rsrp_in"], 3), round(d["sinr_ge0"], 3)) for t, d in dens.items()})

# ---- 3) plan de parámetros radio (sobre la red optimizada)
plan = {}
for tech in ("4G", "5G"):
    st = state[tech]; k = st["k"]
    N1, N2, W = rp.neighbors_from_bestserver(zone, k["serv"], site_idx)
    domain = 504 if tech == "4G" else 1008
    pci = rp.assign_pci_two_stage(N1, N2, W, domain // 3, seed=5)
    v = rp.verify_pci(pci, N1, N2, W)
    # radio P95 de cada celda y Ncs
    nsec = len(site_idx); r95 = np.zeros(nsec)
    for sct in range(nsec):
        m = k["serv"] == sct
        if m.any():
            d = np.hypot(zone.X[m] - pts[site_idx[sct], 0], zone.Y[m] - pts[site_idx[sct], 1])
            r95[sct] = np.percentile(d, 95) / 1000
        else:
            r95[sct] = 0.2
    ncs = np.array([rp.choose_ncs(r) for r in r95]); kroot = np.array([rp.roots_needed(n) for n in ncs])
    roots = rp.assign_roots(N2, kroot, seed=9)
    vr = rp.verify_roots(roots, kroot, N2)
    plan[tech] = dict(N1=N1, N2=N2, W=W, pci=pci, vpci=v, r95=r95, ncs=ncs, kroot=kroot, roots=roots, vroots=vr)
    log(f"{tech} PCI: {v}")
    log(f"{tech} PRACH: {vr} | Ncs: {dict(zip(*np.unique(ncs, return_counts=True)))}")
ntas = max(2, int(round(len(pts) / 45)))
site_ta, cell_ta, _ = rp.ta_plan(pts, site_idx, plan["4G"]["N1"], ntas)
for tech in ("4G", "5G"):
    _, _, tal = rp.ta_plan(pts, site_idx, plan[tech]["N1"], ntas)
    plan[tech]["tal"] = tal
log("TAs:", np.bincount(site_ta).tolist(), "sitios por TA")

# ---- 4) mapas y figuras
# (el diagrama de flujo de la metodología es una figura estática: ver salida/00_diagrama_flujo_metodologia.png)
rep.clutter_map(zone, pts, OUT("01_clutter.png"))
for tech in ("4G", "5G"):
    st = state[tech]
    n = "4g" if tech == "4G" else "5g"
    thr_b = rep.THR_B_4G if tech == "4G" else rep.THR_B_5G
    thr_cm = rep.SINR_COL
    lab = P.TECH[tech]["label"]
    for tag, kk, tl_, az_ in (("antes", st["k0"], st["tilt0"], az0), ("despues", st["k"], st["tilt"], st["az"])):
        ttl = "antes de optimizar" if tag == "antes" else "después de optimizar"
        rep.map_raster(zone, kk["rsrp"], pts, az_, site_idx, f"{lab}\nRSRP exterior – {ttl}", "RSRP (dBm)", OUT(f"{n}_rsrp_exterior_{tag}.png"), rep.RSRP_COL, bounds=rep.RSRP_B)
        rep.map_raster(zone, kk["rsrp_in"], pts, az_, site_idx, f"{lab}\nRSRP interior (con pérdidas O2I) – {ttl}", "RSRP (dBm)", OUT(f"{n}_rsrp_interior_{tag}.png"), rep.RSRP_COL, bounds=rep.RSRP_B)
        rep.map_raster(zone, kk["sinr"], pts, az_, site_idx, f"{lab}\nSINR – {ttl}", "SINR (dB)", OUT(f"{n}_sinr_{tag}.png"), rep.SINR_COL, bounds=rep.SINR_B)
    k = st["k"]
    rep.map_raster(zone, k["rsrq"], pts, st["az"], site_idx, f"{lab}\nRSRQ – red optimizada", "RSRQ (dB)", OUT(f"{n}_rsrq.png"), rep.SINR_COL, bounds=[-30, -20, -17, -14, -11, -9, -7, -5, 0])
    rep.map_raster(zone, k["thr"], pts, st["az"], site_idx, f"{lab}\nTasa pico DL por usuario (Mbps)", "Mbps", OUT(f"{n}_throughput.png"), rep.SINR_COL, bounds=thr_b)
    rep.pci_map(zone, pts, st["az"], site_idx, plan[tech]["pci"], k["serv"], f"{lab}\nPlan de PCI (color = PCI mod 3)", OUT(f"{n}_pci.png"))
    for nm, vec in (("rsrp", k["rsrp"]), ("rsrp_interior", k["rsrp_in"]), ("sinr", k["sinr"]), ("rsrq", k["rsrq"]), ("throughput", k["thr"])):
        rep.export_geotiff(zone, vec, OUT(f"gis_{n}_{nm}.tif"))
rep.hist_figure(zone, state["4G"]["k"], state["5G"]["k"], OUT("histogramas_despues.png"))
rep.hist_figure(zone, state["4G"]["k0"], state["5G"]["k0"], OUT("histogramas_antes.png"))
rep.ta_map(zone, pts, site_ta, state["4G"]["k"]["serv"], site_idx, "Tracking Areas (TA)", OUT("ta_mapa.png"))

# ---- 5) anexo Excel y GIS
lon, lat = zone.lonlat(pts[:, 0], pts[:, 1])
site_rows = [dict(site=f"CHI{i + 1:03d}", lat=float(lat[i]), lon=float(lon[i]), x_utm=float(pts[i, 0]), y_utm=float(pts[i, 1]),
                  ta=int(site_ta[i]) + 1) for i in range(len(pts))]
rep.export_sites_geojson(OUT("gis_sitios.geojson"), site_rows)
F = "Arial"
hdr_fill = PatternFill("solid", fgColor="1F3864")
def sheet(wbk, name, headers, rows, widths=None):
    ws = wbk.create_sheet(name)
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(name=F, bold=True, color="FFFFFF", size=10); c.fill = hdr_fill
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    for r in rows:
        ws.append(r)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = Font(name=F, size=10)
    for i, h in enumerate(headers):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i + 1)].width = (widths[i] if widths else max(12, len(str(h)) + 2))
    ws.freeze_panes = "A2"
    return ws
out = openpyxl.Workbook(); out.remove(out.active)
sheet(out, "Sitios", ["Sitio", "Latitud", "Longitud", "X UTM 17S (m)", "Y UTM 17S (m)", "Altura terreno (m)", "TA"],
      [[r["site"], round(r["lat"], 6), round(r["lon"], 6), round(r["x_utm"], 1), round(r["y_utm"], 1), float(S["4G"].site_z[i]), r["ta"]] for i, r in enumerate(site_rows)])
for tech in ("4G", "5G"):
    st, pl = state[tech], plan[tech]
    t = P.TECH[tech]
    rows = []
    for sct in range(len(site_idx)):
        si = site_idx[sct]; tot_tilt = float(st["tilt"][sct])
        if tech == "4G":
            elec = min(round(tot_tilt), 8); mech = round(tot_tilt) - elec
        else:
            elec, mech = round(tot_tilt), 0
        tal = ",".join(str((7000 if tech == "4G" else 5000) + x + 1) for x in pl["tal"][sct])
        rows.append([f"CHI{si + 1:03d}_{'ABC'[sct % 3]}", f"CHI{si + 1:03d}", round(lat[si], 6), round(lon[si], 6), round(float(st["az"][sct]), 1),
                     t["hbs"], mech, elec, float(st["pw"][sct]), int(pl["pci"][sct]), int(pl["pci"][sct] // 3), int(pl["pci"][sct] % 3), int(pl["pci"][sct] % 30),
                     int(pl["roots"][sct]), int(pl["kroot"][sct]), int(pl["ncs"][sct]), round(float(pl["r95"][sct]), 3),
                     (7000 if tech == "4G" else 5000) + int(cell_ta[sct]) + 1, tal, len(pl["N1"][sct])])
    sheet(out, f"Celdas_{tech}", ["Celda", "Sitio", "Lat", "Lon", "Azimut (°)", "Altura antena (m)", "Tilt mecánico (°)", "Tilt eléctrico (°)", "Δ Potencia (dB)",
                                  "PCI", "PCI grupo (N1)", "PCI id (mod 3)", "PCI mod 30", "Raíz ZC inicial (RootSequenceIndex)", "N.º raíces", "Ncs",
                                  "Radio P95 servido (km)", "TAC", "TAL (TACs)", "N.º vecinas"], rows,
          [14, 10, 10, 10, 10, 10, 10, 10, 10, 8, 10, 10, 10, 16, 9, 7, 12, 8, 18, 9])
    v, vr = pl["vpci"], pl["vroots"]
rows = []
for tech in ("4G", "5G"):
    v, vr = plan[tech]["vpci"], plan[tech]["vroots"]
    rows += [[tech, "Celdas", v["celdas"]], [tech, "Pares de celdas vecinas", v["pares_vecinos"]], [tech, "PCI distintos usados", v["pci_distintos"]],
             [tech, "Colisiones PCI (vecinas directas con mismo PCI)", v["colisiones"]], [tech, "Confusiones PCI (dos vecinas de una celda con mismo PCI)", v["confusiones"]],
             [tech, "Vecinas directas con igual PCI mod 3 (todas)", v["mod3_vecinas"]],
             [tech, "Vecinas con frontera significativa (≥ 500 m)", v["vecinas_significativas"]],
             [tech, "  de ellas con igual PCI mod 3", v["mod3_significativas"]],
             [tech, "% de la frontera entre celdas con igual PCI mod 3", v["frontera_mod3_pct"]], [tech, "Vecinas directas con igual PCI mod 30", v["mod30_vecinas"]],
             [tech, "Pares a ≤2 saltos con igual PCI mod 30", v["mod30_2saltos"]],
             [tech, "PRACH: solapes de raíces a ≤2 saltos", vr["solapes_2saltos"]], [tech, "PRACH: raíces ZC lógicas usadas (de 838)", vr["raices_usadas"]],
             [tech, "PRACH: máx. celdas que reutilizan una raíz", vr["reutilizacion_max"]]]
sheet(out, "Verificacion_PCI_PRACH", ["Tecnología", "Indicador", "Valor"], rows, [12, 62, 10])
rows = []
for k in range(ntas):
    m = site_ta == k
    rows.append([k + 1, 7001 + k, 5001 + k, int(m.sum()), int(m.sum()) * 3, round(float(m.sum()) * zone.area_km2 / len(pts), 1)])
sheet(out, "Tracking_Areas", ["TA", "TAC 4G", "TAC 5G", "Sitios", "Celdas por tecnología", "Área aprox. (km²)"], rows, [8, 10, 10, 10, 18, 16])
rows = []
labels = [("area_rsrp_out", "% área con RSRP ≥ −105 dBm (exterior)"), ("area_rsrp_in", "% área con RSRP ≥ −105 dBm (interior, O2I)"),
          ("area_rsrp_weighted", "% área ponderado exterior/interior por clutter"), ("rsrp_p5", "RSRP excedido en el 95% del área (dBm)"),
          ("rsrp_mean", "RSRP medio (dBm)"), ("sinr_p5", "SINR excedido en el 95% del área (dB)"), ("sinr_p50", "SINR mediana (dB)"),
          ("sinr_ge0", "% área con SINR ≥ 0 dB"), ("sinr_ge5", "% área con SINR ≥ 5 dB"), ("rsrq_mean", "RSRQ medio (dB)"),
          ("thr_mean", "Tasa pico DL media por usuario (Mbps)"), ("thr_p5", "Tasa pico DL excedida en el 95% del área (Mbps)")]
pct = {"area_rsrp_out", "area_rsrp_in", "area_rsrp_weighted", "sinr_ge0", "sinr_ge5"}
for tech in ("4G", "5G"):
    for key, lab in labels:
        f = lambda d: round(d[key] * 100, 1) if key in pct else round(d[key], 2)
        rows.append([tech, lab, f(state[tech]["sm0"]), f(state[tech]["sm"]), f(dens[tech]) if key in dens[tech] else ""])
sheet(out, "KPIs", ["Tecnología", "Indicador", "Antes de optimizar", "Después de optimizar (179 sitios)", "Con +12 sitios de relleno (evaluación)"], rows, [12, 56, 18, 26, 30])
ws = out.create_sheet("Notas")
notes = [f"Capas GIS usadas: {layers}.", "Si las capas son marcadores de posición (DEM plano / clutter sintético) los resultados son PRELIMINARES: cargar DEM y clutter reales y volver a ejecutar run_all.py.",
         "Coordenadas: WGS84 (Lat/Lon) y UTM 17S (EPSG:32717).", "PCI 4G: 0–503; PCI 5G: 0–1007; PCI = 3·N1 + N2.",
         "PRACH: secuencia larga (L = 839), formato 0; raíces lógicas 0–837; Ncs de TS 36.211 Tabla 5.7.2-2 (sin restricción).",
         "TAL: TAs de la celda y de sus celdas vecinas (reduce actualizaciones de TA en el borde)."]
for i, n_ in enumerate(notes):
    ws.cell(row=i + 1, column=1, value=n_).font = Font(name=F, size=10)
ws.column_dimensions["A"].width = 140
out.save(OUT("Anexo_Parametros_Radio_Chiclayo.xlsx"))

summ = dict(layers=layers, nsites=len(pts), isd_m=float(isd), zone_area_km2=zone.area_km2, excel_check={k: list(v) for k, v in chk.items()},
            antes={t: state[t]["sm0"] for t in state}, despues={t: state[t]["sm"] for t in state}, densificacion=dens, validacion_semillas=valid,
            pci={t: plan[t]["vpci"] for t in plan}, prach={t: plan[t]["vroots"] for t in plan},
            ncs={t: {int(k_): int(v_) for k_, v_ in zip(*np.unique(plan[t]["ncs"], return_counts=True))} for t in plan},
            tilt={t: {int(k_): int(v_) for k_, v_ in zip(*np.unique(state[t]["tilt"], return_counts=True))} for t in state},
            pw={t: {float(k_): int(v_) for k_, v_ in zip(*np.unique(state[t]["pw"], return_counts=True))} for t in state},
            tas=np.bincount(site_ta).tolist())
json.dump(summ, open(OUT("resumen_resultados.json"), "w"), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
log("LISTO →", a.out)
