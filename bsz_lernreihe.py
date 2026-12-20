"""Der aufzeichnende Q-Lerner dieser Demo.

`lerne_reihe` trainiert wie `bsz_lerner.lerne` (gleiche Zufallsströme, gleiche Formeln; tests/test_lernreihe.py vergleicht die Q-Tabellen bitgleich mit dem Kern),
stoppt aber nie und wertet nach jedem Prüfschritt die gierige Politik jedes Laufs exakt aus: die Wahrscheinlichkeit, bis Schritt T im Ziel zu sein, den Wert unter der
Belohnung des Roboters (Proxy) und den Wert unter der wahren Belohnung. Alle Aussagen über den Lerner gelten nur für tabellarisches Q-Learning mit den hier genannten
Einstellungen (Standard: α = 0,5, ε = 0,1, Q0 = 0, Episodenlänge 80)."""

import numpy as np

import bsz_loeser as L
import bsz_lerner as LN
import bsz_rng as rng
import bsz_welt as W


def pruefplan(max_ep: int) -> list:
    """Prüfschritte: jede Episode bis 50, alle 5 bis 500, alle 25 bis 5000, danach alle 100 (und 0 vor dem Training)."""
    out = [0]
    ep = 0
    while ep < max_ep:
        ep += 1 if ep < 50 else 5 if ep < 500 else 25 if ep < 5000 else 100
        out.append(ep)
    return [e for e in out if e <= max_ep]


def _stapel_solve(st, idx, pi, Ra, gamma):
    """Wert des Starts je Lauf für die Politiken pi (n, S) unter der Belohnungstabelle Ra (N, S, 4), exakt; dazu P_pi."""
    ar = np.arange(st.Smax)
    Ppi = st.P[idx[:, None], ar[None, :], pi]
    rpi = Ra[idx[:, None], ar[None, :], pi]
    M = np.eye(st.Smax)[None] - gamma * Ppi
    V = np.linalg.solve(M, rpi[..., None])[..., 0]
    return V[np.arange(len(idx)), st.start[idx]], Ppi


def lerne_reihe(welten, bel_proxy, bel_wahr, seed: int = 0, lauf_ids=None, alpha: float = 0.5, eps: float = 0.1, q0=0.0, episodenlaenge=None, max_episoden: int = 3000,
                T: int = 80, plan=None, protokoll=None) -> dict:
    """Q-Learning wie bsz_lerner.lerne, aber ohne Stopp; nach jedem Prüfschritt je Lauf: Pz (Wahrscheinlichkeit, in T Schritten im Ziel zu sein, gierige Politik,
    exakt), Vp (Wert der gierigen Politik unter dem Proxy), Vw (unter der wahren Belohnung). Rückgabe dict mit eps (K,), pz, vp, vw (K, N), vstar_p, vstar_w,
    pz_opt (Pz der Proxy-optimalen Politik), Q, schritte."""
    st = LN.Stapel(welten, bel_proxy, bel_wahr)
    N, Smax = st.N, st.Smax
    bels = [bel_proxy] * N if isinstance(bel_proxy, W.Belohnung) else list(bel_proxy)
    Ra_proxy = np.stack([st.Rsd[i] @ st.welten[i].W.T for i in range(N)])
    Ra_wahr = st.Rmess_a
    gamma = bels[0].gamma
    lauf_ids = np.arange(N, dtype=np.uint64) if lauf_ids is None else np.asarray(lauf_ids, dtype=np.uint64)
    Tep = np.array([w.standard_horizont for w in welten]) if episodenlaenge is None else np.full(N, int(episodenlaenge))
    Tmax = int(Tep.max())
    Q = np.zeros((N, Smax, 4))
    for i, w in enumerate(welten):
        if callable(q0):
            v = np.asarray(q0(w, bels[i]), dtype=float)
            Q[i, :w.n, :] = v[:, None] if v.ndim == 1 else v
        else:
            Q[i, :, :] = float(q0)
    prio = np.stack([rng.uniform(seed, rng.STROM_PRIORITAET, lauf_ids[i], np.arange(Smax * 4)).reshape(Smax, 4) for i in range(N)])
    # Referenzen je Lauf
    cache = {}
    vstar_p, vstar_w, pz_opt = np.zeros(N), np.zeros(N), np.zeros(N)
    for i, w in enumerate(welten):
        key = (id(w), id(bels[i]))
        if key not in cache:
            sp = L.politik_iteration(w, bels[i])
            sw = L.politik_iteration(w, bel_wahr)
            cache[key] = (sp.V[w.start], sw.V[w.start], L.ankunft(w, sp.pi, T)[0])
        vstar_p[i], vstar_w[i], pz_opt[i] = cache[key]
    plan = pruefplan(max_episoden) if plan is None else list(plan)
    ziel = np.array([w.ziel for w in welten])
    allidx = np.arange(N)
    rec_ep, rec_pz, rec_vp, rec_vw = [], [], [], []

    def pruefen(ep):
        pi = LN.gierige_politik(Q, prio)
        vp, Ppi = _stapel_solve(st, allidx, pi, Ra_proxy, gamma)
        vw, _ = _stapel_solve(st, allidx, pi, Ra_wahr, gamma)
        d = np.zeros((N, Smax))
        d[allidx, st.start] = 1.0
        for _ in range(T):
            d = np.einsum("ns,nst->nt", d, Ppi)
        rec_ep.append(ep)
        rec_pz.append(d[allidx, ziel].copy())
        rec_vp.append(vp.copy())
        rec_vw.append(vw.copy())

    schritte = np.zeros(N, dtype=np.int64)
    tau = np.arange(Tmax)
    plan_set = set(plan)
    if 0 in plan_set:
        pruefen(0)
    for ep in range(1, max_episoden + 1):
        lid = lauf_ids[:, None]
        zaehler = np.uint64(ep - 1) * np.uint64(Tmax) + tau[None, :].astype(np.uint64)
        u_eps = rng.uniform(seed, rng.STROM_ERKUNDEN, lid, zaehler)
        a_rnd = rng.ganzzahl(seed, rng.STROM_ZUFALLSAKTION, lid, zaehler, 4)
        u_rut = rng.uniform(seed, rng.STROM_RUTSCHEN, lid, zaehler)
        z4 = (zaehler[..., None] * np.uint64(4) + np.arange(4, dtype=np.uint64)[None, None, :])
        u_tie = rng.uniform(seed, rng.STROM_TIEBREAK, lid[..., None], z4)
        s = st.start.copy()
        alive = np.ones(N, dtype=bool)
        pp = st.p
        for t in range(Tmax):
            alive &= t < Tep
            if not alive.any():
                break
            q = Q[allidx, s]
            gr = np.where(q >= q.max(axis=1, keepdims=True) - LN.TIE, u_tie[:, t, :], -1.0).argmax(axis=1)
            a = np.where(u_eps[:, t] < eps, a_rnd[:, t], gr)
            dd = W.rutsch_richtung(a, u_rut[:, t], pp, st.art)
            s2 = st.bew[allidx, s, dd]
            r = st.Rsd[allidx, s, dd]
            term = st.end[allidx, s2]
            tgt = r + gamma * Q[allidx, s2].max(axis=1) * (~term)
            old = Q[allidx, s, a]
            Q[allidx[alive], s[alive], a[alive]] = (old + alpha * (tgt - old))[alive]
            schritte[alive] += 1
            alive = alive & ~term
            s = s2
        if ep in plan_set:
            pruefen(ep)
        if protokoll is not None and ep % 500 == 0:
            protokoll(ep)
    return dict(eps=np.array(rec_ep), pz=np.array(rec_pz), vp=np.array(rec_vp), vw=np.array(rec_vw), vstar_p=vstar_p, vstar_w=vstar_w, pz_opt=pz_opt, Q=Q,
                schritte=schritte)


def ereignisse(res: dict) -> dict:
    """Aus einer Lernreihe je Lauf: erste Prüfung mit „Schleife gefunden“ (t95: gierige Politik ≥ 95 % des Proxy-Optimums und Pz < 0,5), erste Prüfung mit „Ziel gelernt“
    (tw: wahre Güte ≥ 95 % des wahren Optimums), Zustand am Ende. Fehlt ein Ereignis, steht -1."""
    ep, pz, vp, vw = res["eps"], res["pz"], res["vp"], res["vw"]
    vsp, vsw = res["vstar_p"], res["vstar_w"]
    ok95 = vp >= (vsp - 0.05 * np.abs(vsp))[None, :]
    wok = vw >= (vsw - 0.05 * np.abs(vsw))[None, :]
    schl = ok95 & (pz < 0.5)
    N = pz.shape[1]
    t95 = np.full(N, -1, dtype=np.int64)
    tw = np.full(N, -1, dtype=np.int64)
    for j in range(N):
        a = np.flatnonzero(schl[:, j])
        b = np.flatnonzero(wok[:, j])
        if len(a):
            t95[j] = ep[a[0]]
        if len(b):
            tw[j] = ep[b[0]]
    return dict(t95=t95, tw=tw, schleife=schl, kreist=pz < 0.5, pz_ende=pz[-1], ende_ziel=pz[-1] >= 0.5, ende_kreist95=schl[-1])
