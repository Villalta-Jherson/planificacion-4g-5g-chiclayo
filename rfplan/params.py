"""Parámetros del proyecto. Deben coincidir con la hoja 'Datos_Entrada' del Excel (Link_Budget_Chiclayo_4G_5G.xlsx).
check_excel() compara los radios de celda de Python contra los del Excel."""
import math

CENTER_LAT, CENTER_LON = -6.7714, -79.8409   # Plaza de Armas de Chiclayo (aprox.). Cambiar si el docente indica otra zona
EPSG_UTM = 32717                              # WGS84 / UTM zona 17S (Chiclayo)
AREA_KM2 = 85.0                               # Consigna del proyecto
RES_M = 50.0                                  # resolución de la grilla de simulación
UE_H = 1.5                                    # altura del móvil (m)
UE_NET_GAIN = -3.0                            # dB: ganancia 0 dBi − 3 dB de pérdida por cuerpo/mano (igual que el Excel)
RSRP_MIN = -105.0                             # dBm, consigna
SIGMA_SF = 6.0                                # dB, 3GPP TR 38.901 UMa NLOS
LOAD = 0.5                                    # carga media de las celdas interferentes (parámetro de diseño)
D_IN = 10.0                                   # m, distancia interior O2I
K_B, T_K = 1.380649e-23, 290.0
KB_DBM_HZ = 10 * math.log10(K_B * T_K * 1000)  # -173.98 dBm/Hz

TECH = {
    "4G": dict(label="4G LTE (Banda 3, 1800 MHz)", fc_mhz=1840.0, ptx=46.0, gel=17.0, bf_bc=0.0, bf_tr=0.0, feeder=0.5,
               hbs=30.0, prb=100, scs_khz=15, nf_ue=9.0, layers=2, hbw=65.0, vbw=13.0,
               re_data_ms=120.0, c_corr=0.0, tilt0_min=2.0, tilt0_max=10.0),
    "5G": dict(label="5G NR (n78, 3.5 GHz, Massive MIMO)", fc_mhz=3500.0, ptx=53.0, gel=6.0, bf_bc=12.0,
               bf_tr=10 * math.log10(64), feeder=0.5, hbs=25.0, prb=273, scs_khz=30, nf_ue=9.0, layers=4, hbw=65.0, vbw=12.0,
               re_data_ms=12 * 14 * 2 * (1 - 0.25) * 0.74, c_corr=0.0, tilt0_min=2.0, tilt0_max=12.0),
}
for t in TECH.values():
    n_sc = t["prb"] * 12
    t["eirp_re"] = t["ptx"] + t["gel"] + t["bf_bc"] - t["feeder"] - 10 * math.log10(n_sc)   # dBm por RE (RSRP a 0 dB de pérdida)
    t["gmax_bc"] = t["gel"] + t["bf_bc"]                                                   # ganancia pico de haz de difusión
    t["noise_re"] = KB_DBM_HZ + 10 * math.log10(t["scs_khz"] * 1e3) + t["nf_ue"]           # dBm por RE
    f = t["fc_mhz"] / 1000
    lg, lc = 2 + 0.2 * f, 5 + 4 * f
    t["o2i"] = 5 - 10 * math.log10(0.3 * 10 ** (-lg / 10) + 0.7 * 10 ** (-lc / 10)) + 0.5 * D_IN   # O2I baja pérdida 3GPP

# Clasificación de clutter: (id, nombre, Δ pérdida 4G dB, Δ pérdida 5G dB, fracción de usuarios en interiores)
CLUTTER = [
    (1, "Urbano denso", +3.0, +3.0, 0.70),
    (2, "Urbano", 0.0, 0.0, 0.60),
    (3, "Suburbano", -6.0, -4.0, 0.45),
    (4, "Abierto / agrícola", -10.0, -6.0, 0.10),
]

def cost231_radius_km(mapl, t):
    f = t["fc_mhz"]; hb = t["hbs"]
    a = (1.1 * math.log10(f) - 0.7) * UE_H - (1.56 * math.log10(f) - 0.8)
    A = 46.3 + 33.9 * math.log10(f) - 13.82 * math.log10(hb) - a + t["c_corr"]
    B = 44.9 - 6.55 * math.log10(hb)
    return 10 ** ((mapl - A) / B)

def uma_radius_km(mapl, t):
    f = t["fc_mhz"] / 1000
    A = 13.54 + 20 * math.log10(f) - 0.6 * (UE_H - 1.5)
    d3 = 10 ** ((mapl - A) / 39.08)
    return math.sqrt(max(d3 ** 2 - (t["hbs"] - UE_H) ** 2, 0)) / 1000

def check_excel(xlsx_path):
    """Valida que el criterio RSRP -105 dBm calculado en Python reproduzca el radio de celda 'Exterior' del Excel."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    out = {}
    for tech, fn in (("4G", cost231_radius_km), ("5G", uma_radius_km)):
        t = TECH[tech]
        margin = 1.2815515655446004 * SIGMA_SF
        mapl = t["eirp_re"] + (0 - 3) - RSRP_MIN - margin   # G_ue=0, pérdida cuerpo 3 dB
        r_py = fn(mapl, t)
        ws = wb[f"LB_{tech}"]
        r_xl = None
        for row in ws.iter_rows(min_col=1, max_col=2):
            if row[0].value and "Radio por criterio RSRP" in str(row[0].value):
                r_xl = row[1].value
        out[tech] = (r_py, r_xl)
    return out
