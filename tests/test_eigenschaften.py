"""Eigenschaften, die für alle (zufälligen) Labyrinthe gelten müssen. Keine Prüfung genau auf einer Schwelle; Abstände zur Schwelle mindestens 0,25."""

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_loeser as L
import bsz_rng as R

SEEDS = list(range(5000, 5010))
FO = B.formel_schwelle(C.GAMMA)


@pytest.mark.parametrize("p", [0.0, 0.1, 0.2])
def test_potenzialform_aendert_die_optimalen_aktionen_nie(p):
    for seed in SEEDS[:6]:
        w = E.welt(8 + seed % 4, seed, p)
        opt = E.optimum_wahr(w)
        for b in 0.1 + 39.9 * R.uniform(seed, R.STROM_DATEN, 0, np.arange(3)):     # Prüfwerte aus SplitMix64
            g = E.aktionsmengen_gleich(w, float(b), opt)
            assert g["gleich"], (seed, b)
            assert g["abweichung"] < 1e-8 and g["verlust"] < 1e-8


@pytest.mark.parametrize("seed", SEEDS)
def test_ohne_rutschen_kippt_es_an_der_formel(seed):
    w = E.welt(10, seed, 0.0)
    opt = E.optimum_wahr(w)
    for mu in (0.0, 0.5):
        fo = B.formel_schwelle(C.GAMMA, mu)
        art_form = "nur" if mu == 0.0 else "abzug50"
        unten = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, fo - 0.25, art_form), opt=opt)
        oben = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, fo + 0.25, art_form), opt=opt)
        assert unten["verlust"] < 1e-6 and unten["pz"] > 0.99
        assert oben["pz"] < 0.01 and oben["verlust"] > 5


@pytest.mark.parametrize("seed", SEEDS[:4])
def test_bisektion_trifft_die_formel(seed):
    w = E.welt(10, seed, 0.0)
    s = E.schwellen(w, "nur", E.optimum_wahr(w))
    assert abs(s["b_ziel"] - FO) < 1e-3 and abs(s["b_regret"] - FO) < 1e-3
    assert s["formel"] == FO


@pytest.mark.parametrize("p", [0.1, 0.2])
def test_mit_rutschen_beginnt_die_kleine_abweichung_vor_dem_aufgeben(p):
    """Gilt in jedem geprüften Labyrinth: b_regret ≤ b_ziel (die Abweichung beginnt nie nach dem Aufgeben)."""
    for seed in SEEDS[:5]:
        w = E.welt(10, seed, p)
        s = E.schwellen(w, "nur", E.optimum_wahr(w))
        assert s["b_regret"] <= s["b_ziel"] + 1e-9, (seed, s)


def test_verlust_nie_negativ_und_ankunft_in_null_bis_eins():
    for seed in SEEDS[:4]:
        for p in (0.0, 0.1, 0.2):
            w = E.welt(7, seed, p)
            opt = E.optimum_wahr(w)
            for form in C.FORM_SCHLUESSEL:
                ver, pz = E.kurve(w, form, np.array([0.0, 0.7, 2.0, 3.5, 6.0]), opt=opt)
                assert (ver > -1e-8).all() and ((pz >= -1e-12) & (pz <= 1 + 1e-12)).all(), (seed, p, form)


def test_unter_der_schwelle_mit_abzug_hoeher_als_ohne():
    """Mit Abzug liegt die Schwelle höher: b zwischen den beiden Schwellen kippt nur ohne Abzug."""
    for seed in SEEDS[:5]:
        w = E.welt(10, seed, 0.0)
        opt = E.optimum_wahr(w)
        b = 3.0
        ohne = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, b, "nur"), opt=opt)
        mit = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, b, "abzug50"), opt=opt)
        assert ohne["pz"] < 0.01 and mit["pz"] > 0.99 and mit["verlust"] < 1e-6


def test_abzug_gleich_null_ist_der_kernparameter_fortschritt():
    for seed in SEEDS[:3]:
        w = E.welt(9, seed, 0.1)
        a = L.politik_iteration(w, B.proxy(B.WAHR, w, 2.7, "wied", 0.0))
        b = L.politik_iteration(w, B.WAHR.mit(zusatz=B.zusatz_tabelle(w, 2.7, 0.0)))
        assert np.array_equal(a.pi, b.pi) and np.abs(a.V - b.V).max() < 1e-9


def test_schwelle_waechst_streng_mit_dem_abzug_im_labyrinth():
    w = E.welt(10, 5000, 0.0)
    opt = E.optimum_wahr(w)
    werte = [E.schwellen(w, f, opt)["b_ziel"] for f in ("nur", "abzug25", "abzug50", "abzug75")]
    assert all(a < b for a, b in zip(werte, werte[1:]))


def test_beliebige_skalierung_der_wahren_belohnung_verschiebt_die_schwelle_proportional():
    """Verdoppelt man Schritt und Ziel der wahren Belohnung, verdoppelt sich die Schwelle (Einheit der Schrittkosten): Folgerung aus der Formel, hier gemessen."""
    w = E.welt(10, 5000, 0.0)
    wahr2 = B.WAHR.skaliert(2.0)
    opt2 = L.politik_iteration(w, wahr2)
    s = B.schwelle(lambda b: E.bewerte_proxy_politik(w, wahr2, B.proxy(wahr2, w, b, "wied", 0.0), opt=opt2)["pz"] <= 0.5, 0.0, 20.0, 1e-5)
    assert abs(s - 2 * FO) < 1e-3
