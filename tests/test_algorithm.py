"""Der Bonus, die Formel und die Auswertung gegen Handrechnung (Korridor mit drei Zellen), Kernstandards und einfache Fälle."""

import inspect

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_lerner as LN
import bsz_loeser as L
import bsz_welt as W


def _korridor():
    """Start, Mitte, Ziel in einer Reihe (Abstände 2, 1, 0)."""
    return W.baue_welt(np.zeros((1, 3), dtype=bool), p=0.0)


# ---------- Standardwerte gegen den Kern ----------

def test_konstanten_gleich_kernstandards():
    b = W.Belohnung()
    assert (C.GAMMA, C.SCHRITT, C.ZIEL) == (b.gamma, b.schritt, b.ziel)
    assert B.WAHR.horizont is None and B.WAHR.gamma == C.GAMMA
    w = W.neue_welt(C.DEFAULT_RASTER, seed=C.DEFAULT_SEED)
    assert w.rutschen == C.RUTSCHEN_ART and abs(inspect.signature(W.neue_welt).parameters["anteil"].default - C.REGAL_ANTEIL) < 1e-12
    assert w.standard_horizont == C.T_ANKUNFT
    kw = inspect.signature(LN.lerne).parameters
    assert (kw["alpha"].default, kw["eps"].default, kw["q0"].default) == (C.ALPHA, C.EPS, C.Q0)
    assert C.LERNER_VARIANTEN["standard"] == (C.ALPHA, C.EPS)
    assert LN.TIE == 1e-9 and L.TOL == 1e-9


def test_preset_werte_liegen_auf_den_gittern():
    for name, pr in C.PRESETS.items():
        assert pr["p"] in C.P_WERTE and C.RASTER_MIN <= pr["raster"] <= C.RASTER_MAX and pr["form"] in C.FORMEN, name
        assert C.B_MIN <= pr["b"] <= C.B_MAX and abs(pr["b"] / C.B_SCHRITT - round(pr["b"] / C.B_SCHRITT)) < 1e-12, name


def test_rampengitter_ist_das_bonusgitter():
    assert C.RAMPE_B[0] == C.B_MIN and C.RAMPE_B[-1] == C.B_MAX and len(C.RAMPE_B) == 25
    assert all(abs(b - 0.25 * i) < 1e-12 for i, b in enumerate(C.RAMPE_B))


# ---------- Zusatztabelle ----------

def test_zusatz_gleich_kernparameter_fortschritt():
    w = W.neue_welt(8, seed=5001, p=0.1)
    r_kern = B.WAHR.mit(fortschritt=1.7).tabelle(w)
    r_zusatz = B.WAHR.mit(zusatz=B.zusatz_tabelle(w, 1.7, 0.0)).tabelle(w)
    assert np.abs(r_kern - r_zusatz).max() < 1e-12


def test_zusatz_vorzeichen_im_korridor():
    w = _korridor()
    z = B.zusatz_tabelle(w, 4.0, 0.5)
    # Start (Abstand 2): Osten nähert (+4), Westen bleibt stehen (0); Mitte: Osten +4, Westen entfernt (-2)
    assert z[w.start, W.OST] == 4.0 and z[w.start, W.WEST] == 0.0
    mitte = w.zustand((0, 1))
    assert z[mitte, W.OST] == 4.0 and z[mitte, W.WEST] == -2.0 and z[mitte, W.NORD] == 0.0
    assert not z[w.ziel].any()                                          # im Ziel bleibt der Roboter stehen: kein Näher, kein Weg


def test_zusatz_im_ziel_wird_von_der_belohnung_auf_null_gesetzt():
    w = _korridor()
    prx = B.proxy(B.WAHR, w, 4.0, "wied", 0.5)
    assert not prx.tabelle(w)[w.ziel].any()


def test_proxy_lehnt_unbekannte_form_ab():
    with pytest.raises(ValueError):
        B.proxy(B.WAHR, _korridor(), 1.0, "quatsch")


# ---------- Handbeispiel: Korridor, γ = 0,9 ----------

WAHR09 = W.Belohnung(-1.0, 10.0, gamma=0.9)


def _loes(b, form="wied", mu=0.0):
    w = _korridor()
    return w, L.politik_iteration(w, B.proxy(WAHR09, w, b, form, mu))


def test_handbeispiel_ohne_abzug_b4_geht_hinein():
    w, s = _loes(4.0)
    mitte = w.zustand((0, 1))
    assert abs(s.V[mitte] - (-1 + 10 + 4)) < 1e-9                       # 9 + b = 13
    assert abs(s.V[w.start] - (-1 + 4 + 0.9 * 13.0)) < 1e-9             # 14,7
    assert abs(s.Q[mitte, W.WEST] - (-1 + 0.9 * 14.7)) < 1e-9           # 12,23: Schleife schlechter
    assert s.pi[mitte] == W.OST


def test_handbeispiel_ohne_abzug_b6_pendelt():
    w, s = _loes(6.0)
    mitte = w.zustand((0, 1))
    schleife = (-1 + 0.9 * (-1 + 6.0)) / (1 - 0.81)                      # 3,5 / 0,19
    assert abs(schleife - 18.421052631578945) < 1e-12
    assert abs(s.V[mitte] - schleife) < 1e-9 and schleife > 9 + 6.0
    assert abs(s.V[w.start] - (5.0 + 0.9 * schleife)) < 1e-9             # 21,5789
    assert s.pi[mitte] == W.WEST


@pytest.mark.parametrize("mu,b,hinein", [(0.5, 17.0, True), (0.5, 18.0, False)])
def test_handbeispiel_mit_abzug(mu, b, hinein):
    w, s = _loes(b, "wied", mu)
    mitte = w.zustand((0, 1))
    assert (s.pi[mitte] == W.OST) == hinein
    if hinein:
        assert abs(s.Q[mitte, W.OST] - 26.0) < 1e-9 and abs(s.Q[mitte, W.WEST] - 25.96) < 1e-9
    else:
        assert abs(s.V[mitte] - 27.894736842105264) < 1e-9               # (−1 − 9 + 0,9 · 17) / 0,19


def test_handbeispiel_schwellen_von_hand():
    nenner0, nenner5 = 0.81 + 0.9 - 1, 0.81 + 0.9 - 1 - 0.5
    zaehler = 10 + 0.9 - 9 * 0.81
    assert abs(zaehler - 3.61) < 1e-12
    assert abs(B.formel_schwelle(0.9) - 3.61 / 0.71) < 1e-12 and abs(3.61 / 0.71 - 5.0845070422535) < 1e-9
    assert abs(B.formel_schwelle(0.9, 0.5) - 3.61 / 0.21) < 1e-12 and abs(3.61 / 0.21 - 17.19047619047619) < 1e-9
    assert abs(nenner0 - 0.71) < 1e-12 and abs(nenner5 - 0.21) < 1e-12


def test_handbeispiel_schwelle_im_korridor_per_bisektion():
    w = _korridor()
    mitte = w.zustand((0, 1))
    for mu, soll in ((0.0, 3.61 / 0.71), (0.5, 3.61 / 0.21)):
        f = lambda b: L.politik_iteration(w, B.proxy(WAHR09, w, b, "wied", mu)).pi[mitte] != W.OST   # noqa: E731
        assert abs(B.schwelle(f, 0.0, 60.0, 1e-7) - soll) < 1e-5


@pytest.mark.parametrize("b", [1.0, 4.0, 6.0, 50.0])
def test_handbeispiel_potenzialform_unterschied_19(b):
    w = _korridor()
    mitte = w.zustand((0, 1))
    s = L.politik_iteration(w, B.proxy(WAHR09, w, b, "pot"))
    g = 0.9
    phi = -b * w.manhattan                                                 # Φ = −b · Abstand: Start −2b, Mitte −b, Ziel 0
    hinein = (-1 + 10) + g * phi[w.ziel] - phi[mitte]                      # 9 + b
    r_weg = -1 + g * phi[w.start] - phi[mitte]                             # Mitte → Start
    r_zurueck = -1 + g * phi[mitte] - phi[w.start]                         # Start → Mitte
    schleife = (r_weg + g * r_zurueck) / (1 - g * g)                       # Wert der Schleife, von Hand: −10 + b
    assert abs(hinein - (9 + b)) < 1e-12 and abs(schleife - (-10 + b)) < 1e-9
    assert abs((hinein - schleife) - 19.0) < 1e-9
    assert abs(s.Q[mitte, W.OST] - hinein) < 1e-9 and s.pi[mitte] == W.OST


# ---------- Formel ----------

def test_formel_werte_gamma_099():
    assert [round(B.formel_schwelle(0.99, mu), 3) for mu in C.MUS] == [2.236, 3.012, 4.614, 9.855, 30.943]
    grenze = 0.99 ** 2 + 0.99 - 1
    assert abs(grenze - 0.9701) < 1e-12
    assert B.formel_schwelle(0.99, grenze) == float("inf") and B.formel_schwelle(0.99, 1.0) == float("inf")
    assert np.isfinite(B.formel_schwelle(0.99, grenze - 1e-6))


def test_formel_waechst_mit_dem_abzug():
    werte = [B.formel_schwelle(0.99, mu) for mu in np.linspace(0.0, 0.96, 25)]
    assert all(a < b for a, b in zip(werte, werte[1:]))


def test_bisektion_findet_bekannte_schwelle():
    assert abs(B.schwelle(lambda x: x > np.pi, 0.0, 10.0, 1e-9) - np.pi) < 1e-8
    assert np.isnan(B.schwelle(lambda x: True, 0.0, 10.0))      # schon bei lo wahr
    assert np.isnan(B.schwelle(lambda x: False, 0.0, 10.0))     # bei hi falsch


# ---------- Auswertung ----------

def test_ankunft_und_verlust_ohne_bonus():
    w = W.neue_welt(8, seed=11, p=0.0)
    opt = E.optimum_wahr(w)
    r = E.bewerte_proxy_politik(w, B.WAHR, B.WAHR, opt=opt)
    assert abs(r["verlust"]) < 1e-9 and r["pz"] == 1.0
    assert abs(r["vstar_wahr"] - r["v_wahr"]) < 1e-9


def test_schleife_im_korridor_hat_ankunft_null_und_wert_minus_100():
    w = W.neue_welt(10, seed=5000)
    r = E.bewerte_proxy_politik(w, B.WAHR, B.proxy(B.WAHR, w, 3.0, "wied", 0.0))
    assert r["pz"] == 0.0
    assert abs(r["v_wahr"] - (-100.0)) < 1e-6                           # −1 je Schritt für immer: −1 / (1 − 0,99)
    assert r["verlust"] > 90


def test_zahl_und_prozent():
    assert E.zahl(2.2359, 3) == "2,236" and E.zahl(0.5, 1) == "0,5" and E.zahl(float("nan")) == "–" and E.zahl(float("inf")) == "∞"
    assert E.zahl(12345.6, 1) == "12.345,6" and E.zahl(-8.1191, 1).endswith("8,1")
    assert E.prozent(0.845, 1) == "84,5 %" and E.prozent(1.0) == "100 %"
