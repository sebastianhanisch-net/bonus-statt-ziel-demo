"""Die Lernreihe (bsz_lernreihe.lerne_reihe) gegen den Kern (bsz_lerner.lerne): dieselben Q-Tabellen bitgleich; ein Lauf allein ist derselbe wie im Stapel; die Ereignisse."""

import numpy as np

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_lerner as LN
import bsz_lernreihe as LR


def _labs(p, n=3, raster=7, seed0=700):
    return [E.welt(raster, seed0 + i, p) for i in range(n)]


def test_q_tabellen_bitgleich_zum_kern():
    for p, b, form in ((0.0, 3.0, "nur"), (0.1, 2.5, "nur"), (0.0, 3.0, "abzug50"), (0.1, 6.0, "pot")):
        labs = _labs(p)
        prx = [B.proxy_aus_form(B.WAHR, w, b, form) for w in labs]
        kern = LN.lerne(labs, prx, seed=4, max_episoden=60, stop=False)
        reihe = LR.lerne_reihe(labs, prx, B.WAHR, seed=4, max_episoden=60, T=C.T_ANKUNFT)
        assert np.array_equal(kern["Q"], reihe["Q"]), (p, b, form)


def test_ein_lauf_allein_ist_derselbe_wie_im_stapel():
    labs = _labs(0.1, n=4)
    prx = [B.proxy_aus_form(B.WAHR, w, 3.0, "nur") for w in labs]
    stapel = LR.lerne_reihe(labs, prx, B.WAHR, seed=9, max_episoden=40, T=C.T_ANKUNFT)
    for j in (0, 2, 3):
        allein = LR.lerne_reihe([labs[j]], [prx[j]], B.WAHR, seed=9, lauf_ids=[j], max_episoden=40, T=C.T_ANKUNFT)
        assert np.array_equal(stapel["Q"][j, : allein["Q"].shape[1]], allein["Q"][0]), j
        assert np.allclose(stapel["pz"][:, j], allein["pz"][:, 0], rtol=0, atol=1e-12)         # Werte aus linearen Systemen unterschiedlicher Größe: gleich bis auf die letzte Stelle
        assert np.allclose(stapel["vw"][:, j], allein["vw"][:, 0], rtol=0, atol=1e-9)


def test_gleicher_zufalls_seed_gleiches_ergebnis_anderer_seed_anderes():
    labs = _labs(0.0, n=2)
    prx = [B.proxy_aus_form(B.WAHR, w, 3.0, "nur") for w in labs]
    a = LR.lerne_reihe(labs, prx, B.WAHR, seed=1, max_episoden=30, T=C.T_ANKUNFT)
    b = LR.lerne_reihe(labs, prx, B.WAHR, seed=1, max_episoden=30, T=C.T_ANKUNFT)
    c = LR.lerne_reihe(labs, prx, B.WAHR, seed=2, max_episoden=30, T=C.T_ANKUNFT)
    assert np.array_equal(a["Q"], b["Q"]) and not np.array_equal(a["Q"], c["Q"])


def test_pruefplan():
    plan = LR.pruefplan(2000)
    assert plan[0] == 0 and plan[-1] == 2000 and len(plan) == 201 and all(b > a for a, b in zip(plan, plan[1:]))
    assert plan[1:51] == list(range(1, 51)) and plan[51:55] == [55, 60, 65, 70]
    assert LR.pruefplan(30) == list(range(0, 31))


def test_prueffolge_beginnt_ohne_training_beim_nullwert():
    """Vor dem Training ist Q = 0: die gierige Politik wählt nach fester Priorität, der Wert des Starts ist der einer festen Politik, nie besser als das Optimum."""
    labs = _labs(0.0, n=2)
    prx = [B.proxy_aus_form(B.WAHR, w, 2.0, "nur") for w in labs]
    r = LR.lerne_reihe(labs, prx, B.WAHR, seed=3, max_episoden=5, T=C.T_ANKUNFT)
    assert r["eps"][0] == 0 and (r["vp"][0] <= r["vstar_p"] + 1e-9).all() and (r["vw"] <= r["vstar_w"][None, :] + 1e-9).all()
    assert ((r["pz"] >= -1e-12) & (r["pz"] <= 1 + 1e-12)).all()


def test_ereignisse_aus_kuenstlicher_reihe():
    ep = np.array([0, 1, 2, 3])
    # Lauf 0: Schleife ab Prüfung 2 (≥ 95 % des Proxy-Optimums, Pz < 0,5); Lauf 1: nie
    vp = np.array([[0.0, 0.0], [50.0, 0.0], [96.0, 10.0], [100.0, 20.0]])
    pz = np.array([[0.0, 0.0], [0.9, 0.0], [0.2, 0.0], [0.1, 0.9]])
    vw = np.array([[-90.0, -90.0], [-50.0, -90.0], [-100.0, -9.0], [-100.0, -8.1]])
    res = dict(eps=ep, pz=pz, vp=vp, vw=vw, vstar_p=np.array([100.0, 100.0]), vstar_w=np.array([-8.0, -8.0]))
    ev = LR.ereignisse(res)
    assert ev["t95"].tolist() == [2, -1]
    assert ev["tw"].tolist() == [-1, 3]                       # −8,1 ≥ −8 − 0,4; −9 liegt darunter
    assert ev["ende_ziel"].tolist() == [False, True] and ev["ende_kreist95"].tolist() == [True, False]
    assert ev["kreist"].shape == (4, 2) and ev["kreist"][:, 0].tolist() == [True, False, True, True]
