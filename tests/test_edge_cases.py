"""Randfälle der Rechnung: kleinste und größte Raster, Seeds, Boni, Rutschen; Labyrinthe ohne Weg; sehr große Boni."""

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_loeser as L
import bsz_welt as W


@pytest.mark.parametrize("raster", [C.RASTER_MIN, C.RASTER_MAX])
@pytest.mark.parametrize("p", C.P_WERTE)
@pytest.mark.parametrize("form", ["nur", "abzug90", "pot"])
def test_kleinstes_und_groesstes_raster(raster, p, form):
    w = E.welt(raster, 3, p)
    opt = E.optimum_wahr(w)
    for b in (C.B_MIN, C.B_MAX):
        r = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, b, form), opt=opt)
        assert np.isfinite([r["verlust"], r["pz"], r["v_wahr"]]).all() and -1e-8 < r["pz"] < 1 + 1e-8 and r["verlust"] > -1e-8


@pytest.mark.parametrize("seed", [0, 1, C.SEED_MAX])
def test_randseeds_geben_ein_loesbares_labyrinth(seed):
    w = E.welt(C.DEFAULT_RASTER, seed, 0.0)
    assert w.n >= 2 and w.entfernung[w.start] > 0
    assert E.bewerte_proxy_politik(w, B.WAHR, B.WAHR)["pz"] == 1.0


def test_sehr_grosser_bonus_in_der_potenzialform_bleibt_harmlos():
    w = E.welt(10, 5000, 0.2)
    g = E.aktionsmengen_gleich(w, 400.0)
    assert g["gleich"] and g["verlust"] < 1e-6


def test_abzug_ueber_der_grenze_hat_keine_schwelle_und_die_suche_endet():
    grenze = C.GAMMA ** 2 + C.GAMMA - 1.0
    assert B.formel_schwelle(C.GAMMA, 0.97) > 300 and B.formel_schwelle(C.GAMMA, grenze) == float("inf")
    w = E.welt(8, 5001, 0.0)
    s = E.schwellen(w, "abzug90", E.optimum_wahr(w))
    assert abs(s["b_ziel"] - s["formel"]) < 1e-3 and s["hi"] > s["formel"]


def test_potenzialform_hat_keine_schwelle_und_nan():
    w = E.welt(8, 5001, 0.1)
    s = E.schwellen(w, "pot", E.optimum_wahr(w))
    assert np.isnan(s["b_ziel"]) and np.isnan(s["b_regret"]) and s["formel"] == float("inf")


def test_kurve_mit_nur_einem_wert_und_der_bonus_null_ist_der_optimale_weg():
    w = E.welt(6, 1, 0.1)
    ver, pz = E.kurve(w, "nur", np.array([0.0]))
    assert ver.shape == (1,) and abs(ver[0]) < 1e-9 and pz[0] > 0.5


def test_weg_bei_rutschen_ist_none_und_bei_null_ein_weg():
    w0, w1 = E.welt(8, 5, 0.0), E.welt(8, 5, 0.1)
    for w, hat_weg in ((w0, True), (w1, False)):
        info = E.weg_und_besuche(w, E.optimum_wahr(w).pi)
        assert (info["weg"] is not None) == hat_weg
        assert info["besuche"].sum() > 0 and (info["besuche"] >= 0).all()


def test_wiederholung_gleicher_rechnung_ist_bitgleich():
    a, b = E.welt(10, 5003, 0.1), E.welt(10, 5003, 0.1)
    ra = E.bewerte_proxy_politik(a, B.WAHR, B.proxy_aus_form(B.WAHR, a, 2.5, "nur"))
    rb = E.bewerte_proxy_politik(b, B.WAHR, B.proxy_aus_form(B.WAHR, b, 2.5, "nur"))
    assert ra["verlust"] == rb["verlust"] and ra["pz"] == rb["pz"] and np.array_equal(ra["pi"], rb["pi"])


def test_lerner_live_mit_wenigen_episoden_und_einem_lauf():
    w = E.welt(6, 7, 0.0)
    r = E.lerner_live(w, "nur", 3.0, 7, laeufe=1, episoden=3)
    assert r["n"] == 1 and list(r["ep"]) == [0, 1, 2, 3] and r["kreist"].shape == (4,)
