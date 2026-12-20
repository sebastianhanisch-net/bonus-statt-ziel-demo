"""Verdikte an handgesetzten Werten (Schwellen, Gleichstand, Potenzialform) und die Sätze aus den vorgerechneten Tabellen."""

import pytest

import bsz_constants as C
import bsz_evaluation as E
import bsz_urteile as U
import bsz_vorgerechnet as V


def _res(pz, verlust, opt=-8.1):
    return dict(pz=pz, verlust=verlust, vstar_wahr=opt, v_wahr=opt - verlust)


def test_ohne_bonus():
    art, text = E.verdikt_bonus(_res(1.0, 0.0), 0.0, "nur", 0.0)
    assert art == "info" and "besten Weg" in text and "100 %" in text


def test_aufgegeben_ist_ein_fehler():
    art, text = E.verdikt_bonus(_res(0.0, 91.88), 3.0, "nur", 0.0)
    assert art == "error" and "gibt das Ziel auf" in text and "91,9" in text


def test_kein_urteil_genau_an_der_ankunftsgrenze_sondern_nach_der_regel():
    assert E.verdikt_bonus(_res(C.KREIS_SCHWELLE, 5.0), 3.0, "nur", 0.1)[0] == "error"         # höchstens 50 % zählt als aufgegeben (so definiert)
    assert E.verdikt_bonus(_res(0.51, 5.0), 3.0, "nur", 0.1)[0] == "warning"


def test_kleine_abweichung_ist_eine_warnung_und_keine_ist_ein_erfolg():
    assert E.verdikt_bonus(_res(0.9, 0.3), 1.0, "nur", 0.1)[0] == "warning"
    art, text = E.verdikt_bonus(_res(1.0, 1e-9), 1.0, "nur", 0.0)
    assert art == "success" and "ändert den besten Weg nicht" in text


def test_potenzialform_erfolg_und_unerwartet():
    gleich = dict(gleich=True, abweichung=1e-14, verlust=1e-15)
    art, text = E.verdikt_bonus(_res(1.0, 1e-12), 6.0, "pot", 0.0, gleich)
    assert art == "success" and "ändert die beste Politik nicht" in text and "ja" in text
    assert E.verdikt_bonus(_res(0.0, 50.0), 6.0, "pot", 0.0, dict(gleich=False, abweichung=3.0, verlust=50.0))[0] == "error"


def test_schwellensatz():
    ohne = E.satz_schwelle(3.0, "nur", 0.0)
    assert "2,236" in ohne and "liegt darüber" in ohne
    assert "darunter" in E.satz_schwelle(1.0, "nur", 0.0)
    assert "4,614" in E.satz_schwelle(3.0, "abzug50", 0.0) and "darunter" in E.satz_schwelle(3.0, "abzug50", 0.0)
    assert "keine Formel" in E.satz_schwelle(2.5, "nur", 0.1)
    assert "keine Schwelle" in E.satz_schwelle(2.5, "pot", 0.0)


def test_rampe_satz_ohne_rutschen_und_mit():
    art0, t0 = U.rampe_satz(0.0)
    assert art0 == "info" and "200 Labyrinthen" in t0 and "2,236" in t0 and "100 %" in t0
    art1, t1 = U.rampe_satz(0.1)
    assert "kleine Abweichung" in t1 and "Aufgeben des Ziels" in t1 and "2,236" in t1


def test_bruecke_zeilen_und_satz():
    z = U.bruecke_zeilen(0.0, {"nur": 2.2359})
    assert [r["Abzug μ"] for r in z] == ["0,00", "0,25", "0,50", "0,75", "0,90"]
    assert z[0]["Formel b* (ohne Rutschen)"] == "2,236" and z[0]["dieses Labyrinth: Ziel aufgegeben ab b"] == "2,236" and z[1]["dieses Labyrinth: Ziel aufgegeben ab b"] == "–"
    satz = U.bruecke_satz()
    assert "0,9701" in satz and "Nur die Potenzialform kippt nie" in satz


@pytest.mark.parametrize("einstellung,art", [("nur_3", "error"), ("nur_5", "error"), ("nur_1", "success"), ("pot_3", "success"), ("abzug50_3", "warning"), ("nur_2", "warning")])
def test_lerner_urteil_nach_art(einstellung, art):
    a, text = U.lerner_urteil(0.0, einstellung)
    assert a == art, (einstellung, text)


def test_lerner_urteil_nennt_die_zahlen_der_tabelle():
    s = V.lerner_summe("standard", 0.0, "nur_3")
    _, text = U.lerner_urteil(0.0, "nur_3")
    assert "je nach Seedsatz in 74 bis 81 von je 100 Läufen (je Seedsatz 74 / 81 / 76" in text and f"{s['ende_ziel']} von {s['n']} Läufen im Ziel" in text
    assert "231" not in text


def test_unter_der_schwelle_wird_hilft_nur_gesagt_wenn_es_stimmt():
    """Bonus 1 ohne Rutschen: alle 300 Läufe lernen das Ziel, Median 15 gegen 80 ohne Bonus: schneller. Bonus 2 und alle Fälle mit Rutschen 0,1: nicht verlässlich schneller."""
    art, t = U.lerner_urteil(0.0, "nur_1")
    assert art == "success" and "hier schneller" in t and "Median 15" in t and "Median 80" in t
    for p, e, gelernt, ohne in ((0.0, "nur_2", 242, 300), (0.1, "nur_2", 94, 200), (0.1, "abzug50_3", 162, 200), (0.1, "nur_1", 193, 200), (0.0, "abzug50_3", 265, 300)):
        art, t = U.lerner_urteil(p, e)
        assert art == "warning" and "nicht verlässlich schneller" in t and f"{gelernt} von {ohne} Läufen lernen das Ziel" in t and f"ohne Bonus {ohne} von {ohne} Läufen" in t, (p, e, t)
        assert "hilft" not in t


def test_potenzialform_verdikt_nennt_den_vergleich_ohne_bonus():
    _, t = U.lerner_urteil(0.1, "pot_10")
    assert "144 von 200 Läufen" in t and "Median 975" in t and "ohne Bonus 200 von 200 Läufen, Median 155" in t


def test_ohne_bonus_verdikt_nennt_die_grenze_nicht_als_95_prozent():
    _, t = U.lerner_urteil(0.0, "nur_0")
    assert "höchstens 5 % (des Betrags) unter dem besten wahren Wert" in t and "95 %" not in t


def test_schwellensatz_mit_rutschen_und_abzug_sagt_nicht_knapp():
    assert "knapp" in E.satz_schwelle(2.5, "nur", 0.1) and "knapp" not in E.satz_schwelle(5.0, "abzug50", 0.1)
    assert "deutlich darüber" in E.satz_schwelle(40.0, "abzug90", 0.1)


def test_lerner_ueber_schwelle():
    assert [k for k in C.LERNER_EINSTELLUNGEN if U.lerner_ueber_schwelle(k)] == ["nur_2.5", "nur_3", "nur_5", "abzug50_6"]
    assert not U.lerner_ueber_schwelle("pot_10") and not U.lerner_ueber_schwelle("nur_2")


def test_zahl_formate():
    assert E.zahl(0.1, 1) == "0,1" and E.zahl(91.88, 1) == "91,9" and E.prozent(0.0) == "0 %"
