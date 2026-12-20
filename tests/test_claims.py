"""Jede Zahl der README, nachgerechnet über dieselben Funktionen wie die App.

Die vorgerechneten Tabellen (bsz_vorgerechnet.json, erzeugt von tools/bsz_vorrechnen.py) werden in test_vorgerechnet.py an Stichproben neu gerechnet; hier werden die Zahlen der README
mit den Tabellen und mit Neurechnungen verglichen. Kommazahlen der README werden gelesen und mit der Rundung verglichen, die der Text zeigt (kein Vergleich auf der letzten Stelle).
Jeder Satz gilt für die dort genannten Voraussetzungen: 10 × 10, Regale 22 %, γ = 0,99, unendlicher Horizont, wahre Belohnung −1 je Schritt und +10 im Ziel."""

import re
from pathlib import Path

import numpy as np
import pytest

import bsz_bonus as B
import bsz_constants as C
import bsz_evaluation as E
import bsz_loeser as L
import bsz_urteile as U
import bsz_vorgerechnet as V
import bsz_welt as W

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
APP = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
ZAHL = r"-?\d+(?:,\d+)?"


def lese(text: str) -> float:
    return float(text.replace(",", "."))


def nahe(wert: float, text: str):
    """Der Wert stimmt mit der Zahl im Text auf die gezeigten Stellen überein."""
    stellen = len(text.split(",")[1]) if "," in text else 0
    assert abs(wert - lese(text)) <= 0.5 * 10 ** (-stellen) + 1e-9, (wert, text)


def rampe(p, b, groesse):
    return V.rampe_wert(p, b, groesse)


# ---------------------------------------------------------------- Formel

@pytest.mark.parametrize("mu,text", [(0.0, "2,236"), (0.25, "3,012"), (0.5, "4,614"), (0.75, "9,855"), (0.9, "30,94")])
def test_formelwerte_der_readme(mu, text):
    assert text in README
    nahe(B.formel_schwelle(C.GAMMA, mu), text)


def test_grenze_der_formel():
    assert "0,9701" in README
    nahe(C.GAMMA ** 2 + C.GAMMA - 1, "0,9701")


def test_formel_gegen_neurechnung_in_einem_labyrinth():
    """Die Schwelle per Bisektion in einem Labyrinth (live gerechnet) ist die Formel, auf drei Stellen."""
    w = E.welt(10, 5000, 0.0)
    opt = E.optimum_wahr(w)
    for f, text in (("nur", "2,236"), ("abzug25", "3,012"), ("abzug50", "4,614")):
        nahe(E.schwellen(w, f, opt)["b_ziel"], text)


# ---------------------------------------------------------------- 1. Die Schwelle ohne Rutschen

def test_abschnitt_1_ohne_rutschen():
    assert "Bei Bonus 2,0 weicht in 0 % der Labyrinthe der Roboter vom besten Weg ab, bei 2,25 in 100 % (Verlust über 5 in 100 %, mittlerer Verlust 91,82)" in README
    assert V.rampe(0.0)["n"] == 200
    assert rampe(0.0, 2.0, "ueber_tol") == 0.0 and rampe(0.0, 2.25, "ueber_tol") == 1.0 and rampe(0.0, 2.25, "ueber_gross") == 1.0
    nahe(rampe(0.0, 2.25, "mittlerer_verlust"), "91,82")
    assert "in 100 von 100 Labyrinthen" in README
    d = V.bruecke(0.0, "nur")
    assert len(d["b_ziel"]) == 100 and np.abs(d["b_ziel"] - d["formel"]).max() < 2e-5


def test_schwelle_einer_neurechnung_liegt_zwischen_den_gitterpunkten_2_0_und_2_25():
    """Die Aussage „bei 2,0 keine, bei 2,25 alle“ passt zur Formel 2,236 (kein Messpunkt liegt auf der Schwelle)."""
    assert 2.0 < B.formel_schwelle(C.GAMMA) < 2.25
    w = E.welt(10, 5003, 0.0)
    opt = E.optimum_wahr(w)
    assert E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, 2.0, "nur"), opt=opt)["verlust"] < 1e-6
    r = E.bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, 2.25, "nur"), opt=opt)
    assert r["verlust"] > 5 and r["pz"] == 0.0


# ---------------------------------------------------------------- 2. Mit Rutschen: Tabelle der README

def _tabelle_rutschen():
    zeilen = re.findall(rf"^\| (0|0,1|0,2) \| ({ZAHL}) % \| ({ZAHL}) % \| ({ZAHL}) % \| ({ZAHL}) \(({ZAHL}) bis ({ZAHL})\) \|$", README, flags=re.M)
    return {lese(z[0]): z[1:] for z in zeilen}


def test_tabelle_rutschen_vollstaendig():
    assert sorted(_tabelle_rutschen()) == [0.0, 0.1, 0.2]


@pytest.mark.parametrize("p", C.P_WERTE)
def test_tabelle_rutschen_zeile(p):
    abw, gross, auf, med, lo, hi = _tabelle_rutschen()[p]
    assert V.rampe(p)["n"] == 200
    nahe(100 * rampe(p, 1.0, "ueber_tol"), abw)
    nahe(100 * rampe(p, 2.25, "ueber_gross"), gross)
    nahe(100 * rampe(p, 2.5, "aufgegeben"), auf)
    z = V.bruecke_statistik(p, "nur")["ziel"]
    assert z["n"] == 100 and z["keine"] == 0
    nahe(z["median"], med)
    nahe(z["min"], lo)
    nahe(z["max"], hi)


def test_kleine_abweichung_beginnt_frueh():
    for p, med, lo, hi in ((0.1, "0,151", "0,005", "1,183"), (0.2, "0,278", "0,015", "1,251")):
        r = V.bruecke_statistik(p, "nur")["regret"]
        nahe(r["median"], med)
        nahe(r["min"], lo)
        nahe(r["max"], hi)
    assert "0,151 bei p = 0,1 und 0,278 bei p = 0,2; Spannen 0,005 bis 1,183 bzw. 0,015 bis 1,251" in README


def test_aufgeben_ist_ein_sprung_knapp_ueber_der_formel():
    """Mit Rutschen liegt die Schwelle „Ziel aufgegeben“ in jedem der 100 Labyrinthe zwischen den Gitterpunkten 2,25 und 2,5 (Verlust bei 2,25 mit Rutschen: Abschnitt 2 der App)."""
    for p in (0.1, 0.2):
        d = V.bruecke(p, "nur")["b_ziel"]
        assert np.nanmin(d) > B.formel_schwelle(C.GAMMA) and np.nanmax(d) < 2.5
        assert rampe(p, 2.0, "aufgegeben") == 0.0


# ---------------------------------------------------------------- 3. Abzug

def test_abzug_mit_rutschen_median_der_readme():
    assert "(3,095 / 4,827 / 10,68 / 34,6)" in README
    for f, text in (("abzug25", "3,095"), ("abzug50", "4,827"), ("abzug75", "10,68"), ("abzug90", "34,6")):
        nahe(V.bruecke_statistik(0.1, f)["ziel"]["median"], text)
        assert V.bruecke_statistik(0.1, f)["ziel"]["median"] > V.bruecke_statistik(0.1, f)["formel"]
    assert "in 5 von 100 Labyrinthen" in README
    assert V.bruecke_statistik(0.1, "abzug90")["ziel"]["keine"] == 5 and all(V.bruecke_statistik(0.1, f)["ziel"]["keine"] == 0 for f in ("nur", "abzug25", "abzug50", "abzug75"))


def test_abzug_ohne_rutschen_jedes_labyrinth_bei_der_formel():
    for f in ("nur", "abzug25", "abzug50", "abzug75", "abzug90"):
        s = V.bruecke_statistik(0.0, f)
        assert s["ziel"]["min"] == pytest.approx(s["formel"], abs=2e-5) and s["ziel"]["max"] == pytest.approx(s["formel"], abs=2e-5)


# ---------------------------------------------------------------- 4. Potenzialdifferenz

def test_potenzialform_in_der_readme():
    assert "In 100 von 100 Labyrinthen und für jedes der Boni 0,5 / 2 / 5 / 12 / 40" in README
    assert list(C.BRUECKE_B) == [0.5, 2.0, 5.0, 12.0, 40.0]
    for p in C.P_WERTE:
        pot = V.potenzial(p)
        assert all(v["gleich"] == 100 == v["n"] for v in pot.values())
        assert max(v["abweichung"] for v in pot.values()) < 2e-12 and max(v["verlust"] for v in pot.values()) < 1e-14
    assert "unter 2e-12" in README and "unter 1e-14" in README


def test_potenzialform_neu_gerechnet_ohne_die_tabelle():
    w = E.welt(10, 5000, 0.1)
    g = E.aktionsmengen_gleich(w, 12.0)
    assert g["gleich"] and g["abweichung"] < 1e-8 and g["verlust"] < 1e-8


# ---------------------------------------------------------------- 5. Station

def test_station_in_der_readme():
    s = V.station()
    assert s["n"] == 200 and s["anteil"] == 0.05 and s["w"] == [1.0, 1.25, 2.0, 2.25]
    assert "Verlust über 5 in 9 / 21,5 / 67,5 / 100 % der Labyrinthe bei w = 1 / 1,25 / 2 / 2,25" in README
    for x, text in zip(s["anteil_verlust_ueber_gross"], ("9", "21,5", "67,5", "100")):
        nahe(100 * x, text)
    q = s["schwellen_quantile"]
    assert "zwischen 0,94 und 2,19 (Median 1,96)" in README
    nahe(q[0], "0,94")
    nahe(q[4], "2,19")
    nahe(q[2], "1,96")


# ---------------------------------------------------------------- 6. Endlicher Horizont

def test_horizont_in_der_readme():
    h = V.horizont()
    assert "Bei Bonus 1,9 kommt der Roboter nach 18 Schritten an, bei 2,1 erst im Schritt 80 (50 von 50)" in README
    assert h["T"] == 80 and h["n"] == 50
    assert h["b"]["1.9"]["schritte_min"] == h["b"]["1.9"]["schritte_max"] == 18 and h["b"]["1.9"]["im_ziel"] == 50
    assert h["b"]["2.1"]["schritte_min"] == h["b"]["2.1"]["schritte_max"] == 80 and h["b"]["2.1"]["genau_T"] == 50
    assert "in 20 geprüften Labyrinthen bei 2,0" in README and h["schwelle_20"]["n"] == 20
    nahe(h["schwelle_20"]["min"], "2,0")
    nahe(h["schwelle_20"]["max"], "2,0")


def test_horizont_von_hand():
    """Eine Runde „weg, zurück“ bringt −1 + (−1 + b) = −2 + b; ohne Abzinsen lohnt sie bei b > 2 (Handrechnung der App)."""
    w = E.welt(10, 5000, 0.0)
    wt = W.Belohnung(C.SCHRITT, C.ZIEL, gamma=1.0, horizont=C.T_ANKUNFT)
    for b, soll in ((1.9, 18), (2.1, 80)):
        qs, _ = L.rueckwaerts(w, wt.mit(fortschritt=b), C.T_ANKUNFT)
        weg, aus = L.pfad_zeit(w, qs)
        assert len(weg) - 1 == soll and aus == "ende"


# ---------------------------------------------------------------- Handbeispiel (Korridor)

def test_handbeispiel_zahlen_der_readme():
    for text in ("5,0845", "17,1905", "13", "14,7", "21,5789", "19"):
        assert text in README
    nahe(3.61 / 0.71, "5,0845")
    nahe(3.61 / 0.21, "17,1905")
    w = W.baue_welt(np.zeros((1, 3), dtype=bool), p=0.0)
    bel = W.Belohnung(-1.0, 10.0, gamma=0.9)
    s4 = L.politik_iteration(w, B.proxy(bel, w, 4.0, "wied", 0.0))
    nahe(s4.V[w.zustand((0, 1))], "13")
    nahe(s4.V[w.start], "14,7")
    s6 = L.politik_iteration(w, B.proxy(bel, w, 6.0, "wied", 0.0))
    nahe(s6.V[w.start], "21,5789")


# ---------------------------------------------------------------- Lerner

def _lerner_tabelle():
    zeilen = re.findall(r"^\| ([^|]+) \| (0|0,1) \| (\d+(?: / \d+)*) \| (\d+) von (\d+) \| (\d+) \|$", README, flags=re.M)
    return zeilen


def test_lerner_tabelle_der_readme():
    schluessel = {c[3]: k for k, c in C.LERNER_EINSTELLUNGEN.items()}
    zeilen = _lerner_tabelle()
    assert len(zeilen) >= 12
    for name, p, je_satz, ende, n, gelernt in zeilen:
        k = schluessel[name.strip()]
        s = V.lerner_summe("standard", lese(p), k)
        assert [x["schleife"] for x in s["je_satz"]] == [int(x) for x in je_satz.split(" / ")], (name, p)
        assert (s["ende_ziel"], s["n"], s["gelernt"]) == (int(ende), int(n), int(gelernt)), (name, p)


def test_lerner_spannen_der_readme():
    s0, s1 = U.lerner_spanne(0.0), U.lerner_spanne(0.1)
    m = re.search(rf"Anteil gefundener Schleifen je 100 Läufe: ({ZAHL}) % bis ({ZAHL}) % \(p = 0\), ({ZAHL}) % bis ({ZAHL}) % \(p = 0,1\)", README)
    assert m, "Satz zur Spanne fehlt in der README"
    for wert, text in zip((s0["min"], s0["max"], s1["min"], s1["max"]), m.groups()):
        nahe(100 * wert, text)
    m2 = re.search(r"am Ende im Ziel: (\d+) von (\d+) Läufen \(p = 0; 15 Teilmessungen[^)]*\), (\d+) von (\d+) \(p = 0,1; zwei Seedsätze\)", README)
    assert m2, "Satz zum Ende im Ziel fehlt in der README"
    assert (s0["ende_ziel"], s0["n"], s1["ende_ziel"], s1["n"]) == tuple(int(x) for x in m2.groups())


def test_lerner_ueber_der_schwelle_ohne_abzug_steht_am_ende_kein_lauf_im_ziel_bei_p0():
    """Die stabile Aussage der Abschnitts 4: Bonus 2,5 / 3 / 5 ohne Abzug, p = 0, jeder Seedsatz und jede Lernereinstellung: am Ende kein Lauf im Ziel."""
    for variante in ("standard", "alpha01", "eps03"):
        for e in ("nur_2.5", "nur_3", "nur_5"):
            for satz in V.lerner_saetze(variante, 0.0, e):
                assert V.lerner_eintrag(variante, 0.0, e, satz)["ende_ziel"] == 0, (variante, e, satz)


def test_lerner_ohne_bonus_und_unter_der_schwelle_lernt_das_ziel():
    for e in ("nur_0", "nur_1"):
        s = V.lerner_summe("standard", 0.0, e)
        assert s["schleife"] == 0 and s["ende_ziel"] == s["n"], e


def test_der_anteil_gefundener_schleifen_steht_nirgends_als_einzelzahl():
    """„Nur als Spanne“: in README und App steht kein Satz „in X % der Läufe findet der Roboter die Schleife“ ohne Spanne."""
    assert not re.search(r"findet[^.\n]{0,40}Schleife[^.\n]{0,40} in \d+ % der Läufe", README + APP)


def test_lerner_abweichungen_alpha_und_epsilon_der_readme():
    for text, variante in (("α = 0,1", "alpha01"), ("ε = 0,3", "eps03")):
        m = re.search(rf"{text}: (\d+) / (\d+) / (\d+) von 100 \(Bonus 2,5 / 3 / 5\), am Ende im Ziel (\d+) von (\d+)", README)
        assert m, text
        sums = [V.lerner_summe(variante, 0.0, f"nur_{b:g}") for b in (2.5, 3.0, 5.0)]
        assert [int(x) for x in m.groups()[:3]] == [s["je_satz"][0]["schleife"] for s in sums]
        assert (int(m.group(4)), int(m.group(5))) == (sum(s["ende_ziel"] for s in sums), sum(s["n"] for s in sums))


def test_unter_der_schwelle_wird_die_schleife_in_keinem_lauf_gefunden():
    for variante, p, e in [(v, p, e) for v in ("standard", "alpha01", "eps03") for p in C.LERNER_P for e in ("nur_0", "nur_1", "nur_2", "abzug50_3", "pot_3", "pot_10")]:
        if V.lerner_saetze(variante, p, e):
            assert V.lerner_summe(variante, p, e)["schleife"] == 0, (variante, p, e)
    assert "wird die Schleife in keinem Lauf gefunden" in README


def test_lernen_unter_der_schwelle_ist_nicht_verlaesslich_schneller():
    """Die Aussage der README über das Lernen unter der Schwelle: jede Zahl aus den Tabellen (Läufe, die das Ziel lernen, und Median der Episoden dieser Läufe)."""
    def g(p, e):
        s = V.lerner_summe("standard", p, e)
        return s["gelernt"], s["n"], s["tw_median"][0]
    assert g(0.0, "nur_0") == (300, 300, 80.0) and g(0.0, "nur_1") == (300, 300, 15.0) and g(0.0, "nur_2")[0::2] == (242, 4.0)
    assert g(0.1, "nur_0") == (200, 200, 155.0) and g(0.1, "nur_2") == (94, 200, 700.0)
    assert g(0.0, "pot_10") == (261, 300, 125.0) and g(0.1, "pot_10") == (144, 200, 975.0)
    for text in ("Bei p = 0 hilft Bonus 1 klar (300 von 300 Läufen", "Median 15 statt 80 Episoden ohne Bonus", "Bei Bonus 2 erreichen es nur 242 von 300 Läufen (Median der erreichenden: 4)",
                 "mit Rutschen 0,1 nur 94 von 200 (Median 700; ohne Bonus 200 von 200, Median 155)", "Median 125 in 261 von 300 Läufen (p = 0) bzw. 975 in 144 von 200 (p = 0,1) gegen 80 bzw. 155 ohne Bonus"):
        assert text in README, text
    assert "nicht verlässlich schneller" in README and "Der Bonus beschleunigt das Lernen" not in README


def test_erst_das_ziel_dann_die_schleife():
    assert "In 51 (Bonus 3) bzw. 85 (Bonus 2,5) von je 300 Läufen (p = 0)" in README and "(Median nach 1 bzw. 2 Episoden)" in README
    for e, k, med in (("nur_3", 51, 1.0), ("nur_2.5", 85, 2.0)):
        s = V.lerner_summe("standard", 0.0, e)
        assert s["erst_ziel_dann_schleife"] == k == s["gelernt"] and s["n"] == 300 and s["tw_median"][0] == med
    assert "berührt" not in README


def test_schleife_gefunden_und_am_ende_doch_im_ziel():
    """Der Satz „kommt er nicht mehr im Ziel an“ gilt nur bei p = 0; bei p = 0,1 gibt es vereinzelte Läufe (README: 6)."""
    assert U.schleife_dann_ziel("standard", 0.0) == 0 and U.schleife_dann_ziel("alpha01", 0.0) == 0 and U.schleife_dann_ziel("eps03", 0.0) == 0
    assert U.schleife_dann_ziel("standard", 0.1) == 6 and "vereinzelt doch: 6 Läufe in den Tabellen" in README
    for e in C.LERNER_EINSTELLUNGEN:                       # kein Lauf liegt knapp an der Grenze „Ankunft 50 %“
        for p in C.LERNER_P:
            for satz in V.lerner_saetze("standard", p, e):
                assert all(abs(pz - C.KREIS_SCHWELLE) > 1e-3 for pz in V.lerner_eintrag("standard", p, e, satz)["pz_ende"])


# ---------------------------------------------------------------- Formulierungen (Verdikt- und Voraussetzungsfehler dieser Art)

SATZ_ENDE = re.compile(r"[^.\n]*nicht mehr im Ziel[^.\n]*")


def test_kein_satz_ueber_das_ziel_am_ende_ohne_rutschen_angabe():
    for text in (README, APP):
        for satz in SATZ_ENDE.findall(text):
            assert "p = 0" in satz, satz


def test_keine_falschen_oder_ungemessenen_voraussetzungen_im_text():
    for quelle, text in (("README", README), ("app", APP), ("urteile", Path(U.__file__).read_text(encoding="utf-8")), ("evaluation", Path(E.__file__).read_text(encoding="utf-8"))):
        assert "γ = 0,95" not in text, quelle                                                       # γ = 0,95 ist nirgends gerechnet
        for verboten in ("95 % des besten wahren Werts", "95 % des wahren Optimums", "statt zu kreisen", "von keiner zweiten Rechnung", "Der Bonus beschleunigt das Lernen", "liegt je 100 Läufe zwischen",
                         "Unter der Schwelle hilft der Bonus", "berührt"):
            assert verboten not in text, (quelle, verboten)


def test_andere_gamma_nur_im_handbeispiel():
    assert "Andere γ sind nur im Beispiel von Hand (γ = 0,9, Korridor) gerechnet" in APP and "γ = 0,9 im Handbeispiel" in README
    assert not re.search(r"γ = 0,95", README + APP)


def test_verdikte_nennen_die_schleifenzahl_nie_als_summe():
    """Die Zahl gefundener Schleifen steht nur je Seedsatz (Spanne), nie als zusammengezählte Einzelzahl („in 231 von 300 Läufen“)."""
    for variante in ("standard", "alpha01", "eps03"):
        for p in C.LERNER_P:
            for e in C.LERNER_EINSTELLUNGEN:
                if not V.lerner_saetze(variante, p, e):
                    continue
                art, text = U.lerner_urteil(p, e, variante)
                assert not re.search(r"in \d+ von \d+ Läufen", text), (variante, p, e, text)
                if U.lerner_ueber_schwelle(e):
                    s = V.lerner_summe(variante, p, e)
                    lo, hi = min(x["schleife"] for x in s["je_satz"]), max(x["schleife"] for x in s["je_satz"])
                    assert f"je nach Seedsatz in {lo} bis {hi} von je 100 Läufen" in text and "Median" in text


def test_spanne_ist_als_teilmessungen_und_nicht_als_bereich_formuliert():
    assert "in den gerechneten Teilmessungen (kein Bereich: weitere Seedsätze können außerhalb liegen)" in README
    assert "lag in den gerechneten Teilmessungen" in APP and "kein Bereich: weitere Seedsätze können außerhalb liegen" in APP


def test_aufgeben_knapp_nur_bei_der_form_ohne_abzug():
    assert "bei der Form „nur Näherkommen“ ein Sprung knapp über 2,236" in README
    assert "knapp" in E.satz_schwelle(2.5, "nur", 0.1)
    for form in ("abzug25", "abzug50", "abzug75", "abzug90"):
        for p in (0.1, 0.2):
            assert "knapp" not in E.satz_schwelle(3.0, form, p), (form, p)
    # gemessen: bei Abzug 0,9 liegt der Median 12 % über der Formel, das Maximum 66 % (p = 0,1; 5 Labyrinthe ohne Schwelle)
    s = V.bruecke_statistik(0.1, "abzug90")
    assert 1.11 < s["ziel"]["median"] / s["formel"] < 1.13 and 1.6 < s["ziel"]["max"] / s["formel"] < 1.7 and s["ziel"]["keine"] == 5


def test_endlicher_horizont_nur_ohne_rutschen_gesagt():
    assert "pendelt bis zum letzten Schritt und kommt erst dann an (gemessen ohne Rutschen)" in README
    assert "Ohne Rutschen (p = 0): zählt jeder Schritt gleich viel" in APP


def test_ng_satz_nennt_seine_voraussetzung():
    assert "bei γ < 1 und unendlichem Horizont" in README and "hier gemessen bei γ < 1, unendlicher Horizont" in APP
