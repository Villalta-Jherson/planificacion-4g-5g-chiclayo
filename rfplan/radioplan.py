"""Planificación de parámetros radio: vecinas, PCI (mod 3 / mod 30), raíces PRACH Zadoff-Chu con Ncs, y Tracking Areas (TA/TAL)."""
import numpy as np
from collections import Counter

NCS_839 = [13, 15, 18, 22, 26, 32, 38, 46, 59, 76, 93, 119, 167, 279, 419]   # TS 36.211 Tabla 5.7.2-2 / TS 38.211 Tabla 6.3.3.1-5 (conjunto sin restricción)
N_ZC = 839
N_ROOTS = 838

# ------------------------------------------------------------------ vecinas
def neighbors_from_bestserver(zone, serv, site_idx, min_border_px=3):
    """Devuelve vecinas directas (N1), vecinas a 2 saltos (N2) y peso de frontera (píxeles compartidos)."""
    g = zone.to_grid(serv, fill=-1).astype(int)
    cnt = Counter()
    for a, b in ((g[:, :-1], g[:, 1:]), (g[:-1, :], g[1:, :])):
        m = (a >= 0) & (b >= 0) & (a != b)
        lo = np.minimum(a[m], b[m]); hi = np.maximum(a[m], b[m])
        for i, j in zip(lo.tolist(), hi.tolist()):
            cnt[(i, j)] += 1
    nsec = len(site_idx)
    N1 = [set() for _ in range(nsec)]
    for (i, j), c in cnt.items():
        if c >= min_border_px:
            N1[i].add(j); N1[j].add(i)
    by_site = {}
    for s, si in enumerate(site_idx):
        by_site.setdefault(si, []).append(s)
    for secs in by_site.values():          # sectores del mismo sitio siempre son vecinos
        for a in secs:
            for b in secs:
                if a != b:
                    N1[a].add(b)
    N2 = [set(n) for n in N1]
    for i in range(nsec):
        for j in N1[i]:
            N2[i] |= N1[j]
        N2[i].discard(i)
    W = {}
    for (i, j), c in cnt.items():
        if c >= min_border_px:
            W[(i, j)] = W[(j, i)] = c
    return N1, N2, W

# ------------------------------------------------------------------ PCI
def assign_pci(N1, N2, domain, seed=1, passes=8, use_mod3=True, use_mod30=True):
    """Asignación de PCI. Restricción dura: ningún par dentro de 2 saltos de vecindad comparte PCI (sin colisión ni confusión).
    Restricciones blandas: minimizar mod 3 iguales entre vecinas directas y mod 30 iguales entre vecinas a 2 saltos."""
    n = len(N1)
    rng = np.random.default_rng(seed)
    code = -np.ones(n, int)
    usage = np.zeros(domain)
    dom = np.arange(domain)
    order = sorted(range(n), key=lambda i: (-len(N2[i]), i))

    def best(i):
        c = np.zeros(domain)
        nb2 = np.array([code[j] for j in N2[i] if code[j] >= 0], int)
        nb1 = np.array([code[j] for j in N1[i] if code[j] >= 0], int)
        if nb2.size:
            forb = np.zeros(domain, bool); forb[nb2] = True
            c += 1e6 * forb
            if use_mod30:
                c += 10 * np.bincount(nb2 % 30, minlength=30)[dom % 30]
        if nb1.size:
            if use_mod3:
                c += 100 * np.bincount(nb1 % 3, minlength=3)[dom % 3]
            if use_mod30:
                c += 50 * np.bincount(nb1 % 30, minlength=30)[dom % 30]
        c += 0.01 * usage + rng.random(domain) * 1e-3
        return int(np.argmin(c))

    for i in order:
        code[i] = best(i); usage[code[i]] += 1
    for _ in range(passes):
        changed = 0
        for i in order:
            usage[code[i]] -= 1
            new = best(i)
            changed += new != code[i]
            code[i] = new; usage[new] += 1
        if changed == 0:
            break
    return code

def color_mod3(N1, W, seed=1, steps=60000, T0=60.0):
    """Etapa A: PCI mod 3 (0,1,2) por recocido simulado, minimizando conflictos entre vecinas directas ponderados por la frontera."""
    n = len(N1); rng = np.random.default_rng(seed)
    col = rng.integers(0, 3, n)
    nb = [(list(N1[i]), np.array([W.get((i, j), 50) for j in N1[i]], float)) for i in range(n)]
    cur = sum(W.get((i, j), 50) for i in range(n) for j in N1[i] if j > i and col[i] == col[j])
    best = (cur, col.copy())
    for it in range(steps):
        T = T0 * (1 - it / steps) + 1e-3
        i = rng.integers(n); new = (col[i] + rng.integers(1, 3)) % 3
        js, ws = nb[i]; cc = col[js]
        d = ws[cc == new].sum() - ws[cc == col[i]].sum()
        if d <= 0 or rng.random() < np.exp(-d / T):
            col[i] = new; cur += d
            if cur < best[0]:
                best = (cur, col.copy())
    return best[1]

def assign_pci_two_stage(N1, N2, W, n_groups, seed=1, passes=8):
    """Etapa A: PCI mod 3 por coloreo ponderado. Etapa B: grupo N1 (PCI = 3·g + c) distinto entre celdas a ≤2 saltos (sin colisión
    ni confusión) y con PCI mod 30 distinto entre vecinas cercanas."""
    wcost = lambda c: sum(W.get((i, j), 50) for i in range(len(N1)) for j in N1[i] if j > i and c[i] == c[j])
    col = min((color_mod3(N1, W, seed + r) for r in range(6)), key=wcost)
    n = len(N1); rng = np.random.default_rng(seed)
    grp = -np.ones(n, int); usage = np.zeros(n_groups); g_all = np.arange(n_groups)
    order = sorted(range(n), key=lambda i: (-len(N2[i]), i))
    pci_of = lambda i, g: 3 * g + col[i]
    def best(i):
        pc = 3 * g_all + col[i]
        c = np.zeros(n_groups)
        nb2 = [j for j in N2[i] if grp[j] >= 0]
        if nb2:
            forb = np.zeros(n_groups, bool)
            used = np.array([pci_of(j, grp[j]) for j in nb2])
            c += 1e6 * np.isin(pc, used)
            c += 10 * np.bincount(used % 30, minlength=30)[pc % 30]
        nb1 = [j for j in N1[i] if grp[j] >= 0]
        if nb1:
            u1 = np.array([pci_of(j, grp[j]) for j in nb1])
            c += 50 * np.bincount(u1 % 30, minlength=30)[pc % 30]
        c += 0.01 * usage + rng.random(n_groups) * 1e-3
        return int(np.argmin(c))
    for i in order:
        grp[i] = best(i); usage[grp[i]] += 1
    for _ in range(passes):
        ch = 0
        for i in order:
            usage[grp[i]] -= 1; g = best(i); ch += g != grp[i]; grp[i] = g; usage[g] += 1
        if ch == 0:
            break
    return np.array([pci_of(i, grp[i]) for i in range(n)])

def verify_pci(code, N1, N2, W=None):
    n = len(code)
    coll = sum(1 for i in range(n) for j in N1[i] if j > i and code[i] == code[j])
    conf = 0
    for i in range(n):
        nb = sorted(N1[i])
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                conf += code[nb[a]] == code[nb[b]]
    m3 = sum(1 for i in range(n) for j in N1[i] if j > i and code[i] % 3 == code[j] % 3)
    m30_1 = sum(1 for i in range(n) for j in N1[i] if j > i and code[i] % 30 == code[j] % 30)
    m30_2 = sum(1 for i in range(n) for j in N2[i] if j > i and code[i] % 30 == code[j] % 30)
    pairs1 = sum(len(N1[i]) for i in range(n)) // 2
    extra = {}
    if W:
        sig = [(i, j) for (i, j), c in W.items() if i < j and c >= 10]
        extra = dict(vecinas_significativas=len(sig), mod3_significativas=sum(1 for i, j in sig if code[i] % 3 == code[j] % 3),
                     frontera_mod3_pct=round(100 * sum(c for (i, j), c in W.items() if i < j and code[i] % 3 == code[j] % 3) / sum(c for (i, j), c in W.items() if i < j), 1))
    return dict(**extra, colisiones=coll, confusiones=conf, mod3_vecinas=m3, mod30_vecinas=m30_1, mod30_2saltos=m30_2,
                pares_vecinos=pairs1, pci_distintos=len(set(code.tolist())), celdas=n)

# ------------------------------------------------------------------ PRACH (Zadoff-Chu)
def ncs_max_radius_km(ncs, delta_us=7.1):
    """Radio máx. soportado: R = c/2 · (Ncs·T_seq/N_ZC − δ), T_seq = 800 µs (formato 0); δ = dispersión de retardo + guarda (criterio de diseño)."""
    return 0.15 * (ncs * 800.0 / N_ZC - delta_us)

def choose_ncs(radius_km):
    for ncs in NCS_839:
        if ncs_max_radius_km(ncs) >= radius_km:
            return ncs
    return NCS_839[-1]

def roots_needed(ncs):
    return int(np.ceil(64 / (N_ZC // ncs)))

def assign_roots(N2, k_needed, seed=1):
    """Asigna a cada celda un bloque de k raíces ZC lógicas consecutivas; bloques de celdas a ≤2 saltos no se solapan."""
    n = len(N2)
    rng = np.random.default_rng(seed)
    start = -np.ones(n, int)
    usage = np.zeros(N_ROOTS)
    order = sorted(range(n), key=lambda i: (-len(N2[i]), i))
    for i in order:
        k = k_needed[i]
        forb = np.zeros(N_ROOTS, bool)
        for j in N2[i]:
            if start[j] >= 0:
                kj = k_needed[j]
                for off in range(-(k - 1), kj):
                    forb[(start[j] + off) % N_ROOTS] = True
        cand = np.where(~forb)[0]
        if cand.size == 0:
            cand = np.arange(N_ROOTS)
        # elegir el bloque con menor uso (reutilización lo más lejana posible) y dispersión pseudoaleatoria
        use = np.array([usage[(c + np.arange(k)) % N_ROOTS].sum() for c in cand])
        cmin = cand[use == use.min()]
        s = int(rng.choice(cmin))
        start[i] = s
        usage[(s + np.arange(k)) % N_ROOTS] += 1
    return start

def verify_roots(start, k_needed, N2):
    n = len(start)
    conf = 0
    for i in range(n):
        si = {(start[i] + o) % N_ROOTS for o in range(k_needed[i])}
        for j in N2[i]:
            if j > i:
                sj = {(start[j] + o) % N_ROOTS for o in range(k_needed[j])}
                if si & sj:
                    conf += 1
    used = np.zeros(N_ROOTS, int)
    for i in range(n):
        used[(start[i] + np.arange(k_needed[i])) % N_ROOTS] += 1
    return dict(solapes_2saltos=conf, raices_usadas=int((used > 0).sum()), reutilizacion_max=int(used.max()), celdas=n)

# ------------------------------------------------------------------ Tracking Areas
def ta_plan(pts, site_idx, N1, k, seed=3):
    rng = np.random.default_rng(seed)
    ns = len(pts)
    c = [pts[rng.integers(ns)]]
    for _ in range(k - 1):                                   # k-means++
        d = np.min([np.sum((pts - ci) ** 2, 1) for ci in c], axis=0)
        c.append(pts[rng.choice(ns, p=d / d.sum())])
    c = np.array(c)
    for _ in range(100):
        lab = np.argmin(((pts[:, None, :] - c[None]) ** 2).sum(2), 1)
        newc = np.array([pts[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(newc, c):
            break
        c = newc
    site_ta = lab
    cell_ta = site_ta[site_idx]
    tal = []
    for i in range(len(site_idx)):
        s = {int(cell_ta[i])} | {int(cell_ta[j]) for j in N1[i]}
        tal.append(sorted(s))
    return site_ta, cell_ta, tal
