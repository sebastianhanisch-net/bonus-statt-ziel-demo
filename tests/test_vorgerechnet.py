"""Die vorgerechneten Tabellen (bsz_vorgerechnet.json) gegen Stichproben, die hier mit denselben Funktionen wie in der App neu gerechnet werden,
und gegen ihre innere Ordnung (Zahl der Labyrinthe, Spannen, Summen)."""

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_loeser as L
import bsz_lernreihe as LR
import bsz_vorgerechnet as V
import bsz_welt as W

STICHPROBE = 10


# ---------- innere Ordnung ----------

def test_meta_gleich_den_konstanten():
    m = V.daten()["meta"]
    assert (m["gamma"], m["raster"], m["regal_anteil"], m["rutschen"], m["T"]) == (C.GAMMA, 10, C.REGAL_ANTEIL, C.RUTSCHEN_ART, C.T_ANKUNFT)


@pytest.mark.parametrize("p", C.P_WERTE)
def test_rampe_form_und_werte(p):
    r = V.rampe(p)
    assert r["n"] == C.RAMPE_N and list(r["b"]) == list(C.RAMPE_B)
    for k in ("ueber_tol", "ueber_klein", "ueber_gross", "aufgegeben"):
        x = r[k]
        assert len(x) == len(C.RAMPE_B) and ((x >= 0) & (x <= 1)).all()
        assert np.abs(x * r["n"] - np.round(x * r["n"])).max() < 1e-3          # Vielfache von 1/200
    assert (r["ueber_gross"] <= r["ueber_klein"] + 1e-9).all() and (r["ueber_klein"] <= r["ueber_tol"] + 1e-9).all()
    assert r["ueber_tol"][0] == 0.0 and r["mittlerer_verlust"][0] < 1e-6      # ohne Bonus: kein Verlust


@pytest.mark.parametrize("p", C.P_WERTE)
def test_bruecke_form_und_potenzial(p):
    for f in ("nur", "abzug25", "abzug50", "abzug75", "abzug90"):
        d = V.bruecke(p, f)
        assert len(d["b_ziel"]) == len(d["b_regret"]) == C.BRUECKE_N
        assert abs(d["formel"] - B.formel_schwelle(C.GAMMA, C.FORMEN[f][1])) < 1e-5
    pot = V.potenzial(p)
    assert sorted(float(k) for k in pot) == sorted(C.BRUECKE_B)
    assert all(v["gleich"] == v["n"] == C.BRUECKE_N and v["abweichung"] < 1e-7 and v["verlust"] < 1e-7 for v in pot.values())


def test_bruecke_ohne_rutschen_stimmt_mit_der_formel_in_jedem_labyrinth():
    for f in ("nur", "abzug25", "abzug50", "abzug75", "abzug90"):
        d = V.bruecke(0.0, f)
        ok = ~np.isnan(d["b_ziel"])
        assert ok.all() and np.abs(d["b_ziel"][ok] - d["formel"]).max() < 2e-5
        assert np.abs(d["b_regret"][ok] - d["formel"]).max() < 2e-5


def test_quantile_funktion():
    q = V.quantile(np.array([1.0, 2.0, 3.0, np.nan, 5.0]))
    assert (q["min"], q["median"], q["max"], q["keine"], q["n"]) == (1.0, 2.5, 5.0, 1, 5)
    assert V.quantile(np.array([np.nan, np.nan]))["keine"] == 2


def test_lerner_summen_sind_die_summen_der_eintraege():
    for variante, p, e in (("standard", 0.0, "nur_3"), ("standard", 0.0, "nur_2.5"), ("standard", 0.0, "nur_0")):
        s = V.lerner_summe(variante, p, e)
        es = [V.lerner_eintrag(variante, p, e, k) for k in s["saetze"]]
        assert s["n"] == sum(x["n"] for x in es) and s["ende_ziel"] == sum(x["ende_ziel"] for x in es)
        assert len(s["kreist"]) == len(V.lerner_ep()) == 201
        assert s["schleife"] == int(sum(1 for x in es for t in x["t95"] if t >= 0))
        assert s["schleife_kum"][-1] == s["schleife"] and s["gelernt_kum"][-1] == s["gelernt"]
        assert (np.diff(s["schleife_kum"]) >= 0).all() and (np.diff(s["gelernt_kum"]) >= 0).all()


# ---------- Stichproben neu gerechnet ----------

@pytest.mark.parametrize("p", C.P_WERTE)
def test_rampe_stichprobe_neu_gerechnet(p):
    r = V.rampe(p)
    for i in range(STICHPROBE):
        w = E.welt(10, C.RAMPE_SEED0 + i, p)
        ver, pz = E.kurve(w, "nur", C.RAMPE_B)
        assert np.abs(ver - r["stichprobe_verlust"][:, i]).max() < 5e-6, (p, i)
        assert np.abs(pz - r["stichprobe_pz"][:, i]).max() < 5e-6, (p, i)


@pytest.mark.parametrize("p,form", [(0.0, "nur"), (0.0, "abzug50"), (0.1, "nur"), (0.2, "abzug25")])
def test_bruecke_stichprobe_neu_gerechnet(p, form):
    d = V.bruecke(p, form)
    for i in range(0, 12, 3):
        w = E.welt(10, C.RAMPE_SEED0 + i, p)
        s = E.schwellen(w, form)
        for roh, neu in ((d["b_ziel"][i], s["b_ziel"]), (d["b_regret"][i], s["b_regret"])):
            assert (np.isnan(roh) and np.isnan(neu)) or abs(roh - neu) < 3e-5, (p, form, i)


@pytest.mark.parametrize("p", [0.0, 0.2])
def test_potenzial_stichprobe_neu_gerechnet(p):
    for i in range(3):
        w = E.welt(10, C.RAMPE_SEED0 + i, p)
        for b in C.BRUECKE_B:
            g = E.aktionsmengen_gleich(w, b)
            assert g["gleich"] and g["abweichung"] < 1e-7 and g["verlust"] < 1e-7


def test_station_stichprobe_neu_gerechnet():
    s = V.station()
    assert s["n"] == C.RAMPE_N and s["anteil"] == C.STATION_ANTEIL and s["w"] == list(C.STATION_W)
    q = s["schwellen_quantile"]
    assert q == sorted(q)
    gross = []
    for i in range(STICHPROBE):
        w = W.neue_welt(10, seed=C.RAMPE_SEED0 + i, p=0.0, station_anteil=C.STATION_ANTEIL)
        opt = E.optimum_wahr(w)
        gross.append([opt.V[w.start] - L.bewerte(w, B.WAHR, L.politik_iteration(w, B.WAHR.mit(station=x)).pi)[w.start] > C.VERLUST_GROSS for x in C.STATION_W])
    gross = np.array(gross)
    assert gross[:, -1].all()                              # bei w = 2,25 weicht jedes der ersten zehn Labyrinthe stark ab (gespeichert: alle 200)
    assert s["anteil_verlust_ueber_gross"][-1] == 1.0
    assert (np.diff(gross.mean(axis=0)) >= 0).all()        # in der Stichprobe wächst der Anteil mit w


def test_horizont_stichprobe_neu_gerechnet():
    h = V.horizont()
    wt = W.Belohnung(C.SCHRITT, C.ZIEL, gamma=1.0, horizont=C.T_ANKUNFT)
    for i in range(4):
        w = E.welt(10, C.RAMPE_SEED0 + i, 0.0)
        for b, soll in ((0.0, h["b"]["0"]["schritte_min"]), (1.9, h["b"]["1.9"]["schritte_min"]), (2.1, h["b"]["2.1"]["schritte_min"])):
            qs, _ = L.rueckwaerts(w, wt.mit(fortschritt=b), C.T_ANKUNFT)
            weg, aus = L.pfad_zeit(w, qs)
            assert len(weg) - 1 == soll and aus == "ende"
    assert h["b"]["2.1"]["genau_T"] == h["n"] and h["b"]["1.9"]["genau_T"] == 0
    assert h["schwelle_20"]["max"] - h["schwelle_20"]["min"] < 1e-4


def test_lerner_stichprobe_neu_gerechnet():
    """Vier Läufe einzeln neu gerechnet (je Seedsatz 1, 2000 Episoden): Zeitpunkte der Ereignisse und Ausgang wie in der Tabelle; ein Lauf allein ist derselbe wie im Stapel von 100."""
    faelle = [("nur_3", 0.0, 0), ("nur_3", 0.0, 37), ("nur_2.5", 0.1, 12), ("abzug50_3", 0.0, 60)]
    welten, bels = [], []
    for e, p, j in faelle:
        art, mu, b, _ = C.LERNER_EINSTELLUNGEN[e]
        w = E.welt(C.LERNER_RASTER, C.LERNER_SEED_BASIS[1] + j // C.LERNER_LAEUFE_JE, p)
        welten.append(w)
        bels.append(B.proxy(B.WAHR, w, b, art, mu))
    res = LR.lerne_reihe(welten, bels, B.WAHR, seed=1, lauf_ids=[j for _, _, j in faelle], max_episoden=C.LERNER_MAX_EPISODEN, T=C.T_ANKUNFT)
    ev = LR.ereignisse(res)
    for k, (e, p, j) in enumerate(faelle):
        roh = V.lerner_eintrag("standard", p, e, 1)
        assert int(ev["t95"][k]) == roh["t95"][j] and int(ev["tw"][k]) == roh["tw"][j], (e, p, j)
        assert abs(float(ev["pz_ende"][k]) - roh["pz_ende"][j]) < 1e-3
