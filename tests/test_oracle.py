"""Orakel: der exakte Löser (Politik-Iteration) gegen die Aufzählung aller Politiken auf kleinen Labyrinthen.

Auf 3 × 3 (acht Zellen ohne Ziel, 4^8 = 65 536 Politiken) und einem 4 × 4-Labyrinth mit zehn Zellen (4^9 = 262 144 Politiken) wird jede Politik mit der Gleichung
V = (I − γ P_π)^-1 R_π ausgewertet, unabhängig vom Löser. Verglichen werden der beste Wert des Roboters, die Wahl unter Gleichstand und der Verlust am wahren Wert."""

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_loeser as L
import bsz_welt as W

TOL = 1e-8


def _welt_3x3(p):
    return W.baue_welt(np.zeros((3, 3), dtype=bool), p=p)


def _welt_4x4(p):
    wand = np.array([[0, 0, 0, 0], [1, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 1]], dtype=bool)
    return W.baue_welt(wand, p=p)


def _alle_politiken(w, block=32768):
    """Alle Politiken der Zustände ohne das Ziel (im Ziel Aktion 0); in Blöcken von `block`."""
    nt = [s for s in range(w.n) if s != w.ziel]
    n = len(nt)
    for a in range(0, 4 ** n, block):
        idx = np.arange(a, min(a + block, 4 ** n))
        pi = np.zeros((len(idx), w.n), dtype=int)
        for k, s in enumerate(nt):
            pi[:, s] = (idx // 4 ** k) % 4
        yield pi


def _werte_start(w, bel, pi):
    """V(Start) je Politik: unabhängig vom Löser über das lineare System."""
    R = bel.erwartet(w)
    S = w.n
    ar = np.arange(S)
    P = w.P[ar[None, :], pi, :]                                  # (N, S, S)
    r = R[ar[None, :], pi]                                       # (N, S)
    v = np.linalg.solve(np.eye(S)[None] - bel.gamma * P, r[..., None])[..., 0]
    return v[:, w.start]


def _alles(w, bel_proxy, bel_wahr):
    vp, vw, pis = [], [], []
    for pi in _alle_politiken(w):
        vp.append(_werte_start(w, bel_proxy, pi))
        vw.append(_werte_start(w, bel_wahr, pi))
        pis.append(pi)
    return np.concatenate(vp), np.concatenate(vw), np.concatenate(pis)


FAELLE = [
    ("wied", 0.0, 1.0), ("wied", 0.0, 4.0), ("wied", 0.5, 4.0), ("wied", 0.75, 9.0), ("pot", 0.0, 4.0),
]


@pytest.mark.parametrize("bauen", [_welt_3x3, _welt_4x4])
@pytest.mark.parametrize("p", [0.0, 0.1])
@pytest.mark.parametrize("art,mu,b", FAELLE)
def test_exakter_loeser_gleich_aufzaehlung(bauen, p, art, mu, b):
    w = bauen(p)
    prx = B.proxy(B.WAHR, w, b, art, mu)
    vp, vw, pis = _alles(w, prx, B.WAHR)
    sp = L.politik_iteration(w, prx)
    opt = E.optimum_wahr(w)
    # bester Wert des Roboters und bester wahrer Wert: Löser = Maximum über alle Politiken
    assert abs(sp.V[w.start] - vp.max()) < TOL
    assert abs(opt.V[w.start] - vw.max()) < TOL
    # die gewählte Politik gehört zu den für den Roboter besten, und ihr wahrer Wert liegt in der Spanne der besten
    beste = vp >= vp.max() - 1e-7
    assert beste.sum() >= 1
    wert_pi = E.bewerte_proxy_politik(w, B.WAHR, prx, opt=opt)["v_wahr"]
    assert vw[beste].min() - TOL <= wert_pi <= vw[beste].max() + TOL
    # Verlust des Auswerters = Optimum minus wahrer Wert der gewählten Politik, und nie negativ
    r = E.bewerte_proxy_politik(w, B.WAHR, prx, opt=opt)
    assert abs(r["verlust"] - (vw.max() - wert_pi)) < TOL and r["verlust"] > -TOL


def test_potenzialform_aufzaehlung_alle_besten_politiken_sind_auch_wahr_beste():
    """Ng/Harada/Russell, nachgerechnet durch Aufzählung: jede für die Potenzialform beste Politik (am Start) ist auch für die wahre Belohnung beste."""
    for bauen in (_welt_3x3, _welt_4x4):
        w = bauen(0.0)
        for b in (0.5, 4.0, 30.0):
            vp, vw, _ = _alles(w, B.proxy(B.WAHR, w, b, "pot"), B.WAHR)
            beste = vp >= vp.max() - 1e-7
            assert (vw[beste] >= vw.max() - 1e-6).all()


def test_aufzaehlung_zeigt_die_schleife_ueber_der_schwelle():
    """Auf 3 × 3 ohne Abzug: unter der Schwelle ist die am Start beste Politik auch wahr beste, über der Schwelle nicht."""
    w = _welt_3x3(0.0)
    fo = B.formel_schwelle(C.GAMMA)
    for b, gut in ((fo - 0.5, True), (fo + 0.5, False)):
        vp, vw, _ = _alles(w, B.proxy(B.WAHR, w, b, "wied", 0.0), B.WAHR)
        beste = vp >= vp.max() - 1e-7
        assert bool((vw[beste] >= vw.max() - 1e-6).all()) == gut


def test_korridor_alle_sechzehn_politiken():
    w = W.baue_welt(np.zeros((1, 3), dtype=bool), p=0.0)
    bel = W.Belohnung(-1.0, 10.0, gamma=0.9)
    for b, mu in ((4.0, 0.0), (6.0, 0.0), (17.0, 0.5), (18.0, 0.5)):
        prx = B.proxy(bel, w, b, "wied", mu)
        vp, _, pis = _alles(w, prx, bel)
        assert len(vp) == 16
        sp = L.politik_iteration(w, prx)
        assert abs(sp.V[w.start] - vp.max()) < TOL
    # b = 6: die beste Politik ist die Schleife, ihr Wert am Start 21,5789 (Handrechnung)
    prx = B.proxy(bel, w, 6.0, "wied", 0.0)
    vp, _, _ = _alles(w, prx, bel)
    assert abs(vp.max() - (5.0 + 0.9 * (3.5 / 0.19))) < TOL
