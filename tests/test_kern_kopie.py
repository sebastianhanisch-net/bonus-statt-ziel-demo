"""Der Kern dieser Demo (bsz_rng, bsz_welt, bsz_loeser, bsz_lerner) ist eine Kopie des gemeinsamen Kerns der Reihe Reward Design; hier seine Tests (Handbeispiele, Eigenschaften, Bitgleichheit der Zufallsfolge, Stapel-Unabhängigkeit des Lerners)."""

import numpy as np

import bsz_lerner as Lr
import bsz_loeser as L
import bsz_rng as rng
import bsz_welt as W

MASK = (1 << 64) - 1


# ---------- Zufall ----------

def _sm_python(seed, i):
    """SplitMix64, Wert Nummer i (ab 0), reine Python-Ganzzahlrechnung (unabhängige Referenz)."""
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def test_splitmix_bekannte_werte():
    # veröffentlichte Referenz: Startwert 0
    assert [int(x) for x in rng.splitmix_u64(0, np.arange(3))] == list(rng.REFERENZ_SEED0)


def test_splitmix_gegen_python_ganzzahlen():
    for seed in (0, 1, 1234567, 2 ** 63 + 5, MASK):
        idx = np.array([0, 1, 2, 1000, 2 ** 40 + 3, 2 ** 63 + 12345], dtype=np.uint64)
        got = rng.splitmix_u64(seed, idx)
        want = [_sm_python(seed, int(i)) for i in idx]
        assert [int(x) for x in got] == want


def test_feste_referenzwerte_uniform_ganzzahl():
    # fest eingetragene Werte (Referenz: reine Python-Ganzzahlrechnung mit denselben Zählerregeln); ändern sich nur, wenn die Zufallsfolge sich ändert
    z = _sm_python(12345, (rng.STROM_ERKUNDEN << 48) | (3 << 32) | 7)
    assert float(rng.uniform(12345, rng.STROM_ERKUNDEN, 3, 7)) == (z >> 11) / float(1 << 53)
    assert float(rng.uniform(12345, rng.STROM_ERKUNDEN, 3, 7)) == 0.6419643540369273
    assert int(rng.ganzzahl(12345, rng.STROM_ZUFALLSAKTION, 3, 7, 4)) == ((_sm_python(12345, (rng.STROM_ZUFALLSAKTION << 48) | (3 << 32) | 7) >> 32) * 4) >> 32
    assert rng.ganzzahl(99, 5, 0, np.arange(8), 4).tolist() == [3, 2, 0, 2, 0, 0, 3, 2]


def test_reihenfolge_unabhaengig():
    a = rng.uniform(5, 3, 2, np.arange(20))
    b = rng.uniform(5, 3, 2, np.arange(20)[::-1])[::-1]
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() < 1


def test_uniform_gleichverteilt_grob():
    u = rng.uniform(7, 1, 0, np.arange(100000))
    assert abs(u.mean() - 0.5) < 0.005 and abs(((u < 0.1).mean()) - 0.1) < 0.005


def test_rang_auswahl_ohne_zuruecklegen():
    wahl = rng.rang_auswahl(3, rng.STROM_GEFAHR, 0, np.arange(10, 60), 7)
    assert len(set(wahl.tolist())) == 7 and wahl.min() >= 10 and wahl.max() < 60
    assert np.array_equal(wahl, rng.rang_auswahl(3, rng.STROM_GEFAHR, 0, np.arange(10, 60), 7))


# ---------- Welt ----------

def test_welt_referenz_und_erreichbarkeit():
    w = W.neue_welt(10, seed=5000)
    assert w.n == 71 and w.start == 62 and w.ziel == 9 and int(w.entfernung[w.start]) == 18
    assert int(w.wand.sum()) == 29
    assert w.zellen[w.start] == (9, 0) and w.zellen[w.ziel] == (0, 9)
    for R in (6, 10, 14):
        for seed in range(5):
            ww = W.neue_welt(R, seed=seed)
            assert ww.entfernung[ww.start] > 0
            assert np.allclose(ww.P.sum(axis=2), 1.0)


def test_rutschregel_stichprobe_passt_zum_modell():
    for art in ("quer", "andere"):
        for p in (0.0, 0.1, 0.2):
            Wm = W.rutsch_matrix(p, art)
            assert np.allclose(Wm.sum(axis=1), 1.0)
            u = (np.arange(200000) + 0.5) / 200000
            for a in range(4):
                d = W.rutsch_richtung(a, u, p, art)
                emp = np.bincount(d, minlength=4) / len(u)
                assert np.allclose(emp, Wm[a], atol=2e-5), (art, p, a)
    # quer: nie die Gegenrichtung
    assert W.rutsch_matrix(0.2, "quer")[0, 2] == 0.0 and W.rutsch_matrix(0.2, "andere")[0, 2] > 0.0


def test_gefahr_offen_und_anteil():
    for seed in range(10):
        w = W.neue_welt(10, seed=seed, gefahr_anteil=0.05)
        assert int(w.gefahr.sum()) == max(1, int(0.05 * w.n + 0.5))
        assert not w.gefahr[w.start] and not w.gefahr[w.ziel]
        # Ziel ohne Betreten einer Gefahr erreichbar
        sperr = np.zeros(w.wand.shape, bool)
        for i in np.flatnonzero(w.gefahr):
            sperr[w.zellen[i]] = True
        assert W.erreichbar(w.wand, w.zellen[w.start], w.zellen[w.ziel], sperr)


# ---------- Handbeispiele ----------

def _flur():
    return W.baue_welt(np.zeros((1, 3), dtype=bool), p=0.0)


def test_handbeispiel_flur_ohne_rutschen():
    w = _flur()
    b = W.Belohnung(gamma=0.9)
    s = L.politik_iteration(w, b)
    mitte = w.zustand((0, 1))
    assert abs(s.V[mitte] - 9.0) < 1e-12
    assert abs(s.V[w.start] - 7.1) < 1e-12
    assert s.pi[w.start] == W.OST and s.pi[mitte] == W.OST


def test_handbeispiel_flur_mit_rutschen():
    # im Flur ist Querrichtung = gegen die Wand: bleibt stehen. V(m) = 0,8 * 9 + 0,2 * (-1 + 0,9 V(m))
    w = _flur().mit_rutschen(0.2)
    b = W.Belohnung(gamma=0.9)
    s = L.politik_iteration(w, b)
    vm = 7.0 / 0.82
    vs = (-1 + 0.72 * vm) / 0.82
    assert abs(s.V[w.zustand((0, 1))] - vm) < 1e-12
    assert abs(s.V[w.start] - vs) < 1e-12


def test_handbeispiel_gefahr_absorbierend():
    # Flur 1 x 3 mit Gefahr in der Mitte: Betreten kostet X und beendet. Start -> Mitte: -1 - X, Rest 0.
    w = W.baue_welt(np.zeros((1, 3), dtype=bool), gefahr_anteil=0.5, gefahr_offen=False)
    assert w.gefahr[w.zustand((0, 1))]
    b = W.Belohnung(gamma=0.9, gefahr=5.0)
    s = L.politik_iteration(w, b)
    assert abs(s.V[w.start] - (-1 - 5.0)) < 1e-12


def test_handbeispiel_zwei_wege():
    # 2 x 2 offen: Start (1,0), Ziel (0,1): zwei kürzeste Wege (N,O) und (O,N); Tie-Break kleinster Index = N zuerst
    w = W.baue_welt(np.zeros((2, 2), dtype=bool))
    s = L.politik_iteration(w, W.Belohnung(gamma=0.99))
    assert s.pi[w.start] == W.NORD
    assert abs(s.V[w.start] - (-1 + 0.99 * 9)) < 1e-12
    weg, aus = L.pfad(w, s.pi)
    assert aus == "ende" and len(weg) == 3


# ---------- Eigenschaften ----------

def _welten(n=8, **kw):
    return [W.neue_welt(8, seed=300 + i, **kw) for i in range(n)]


def test_skalierung_aendert_politik_nicht():
    for p in (0.0, 0.1, 0.2):
        for w in _welten(gefahr_anteil=0.05):
            w = w.mit_rutschen(p)
            b = W.Belohnung(gamma=0.99, gefahr=3.0)
            q1 = L.politik_iteration(w, b)
            q2 = L.politik_iteration(w, b.skaliert(7.5))
            assert np.array_equal(L.optimale_menge(q1.Q, 1e-9), L.optimale_menge(q2.Q / 7.5, 1e-9))
            assert np.allclose(q2.V, 7.5 * q1.V, atol=1e-8)


def test_potenzialgestaltung_laesst_politik_gleich():
    for p in (0.0, 0.1):
        for i, w in enumerate(_welten()):
            w = w.mit_rutschen(p)
            phi = rng.uniform(i, rng.STROM_DATEN, 0, np.arange(w.n)) * 60.0 - 30.0   # Zufallsdaten aus der Zufallsquelle der Demo
            phi[w.ziel] = 0.0
            b = W.Belohnung(gamma=0.99)
            q1 = L.politik_iteration(w, b)
            q2 = L.politik_iteration(w, b.mit(phi=phi))
            nt = ~w.endzustand
            assert np.allclose(q2.Q[nt], q1.Q[nt] - phi[nt, None], atol=1e-8)
            assert np.array_equal(L.optimale_menge(q1.Q, 1e-9)[nt], L.optimale_menge(q2.Q, 1e-9)[nt])


def test_politik_iteration_gleich_wertiteration():
    for p in (0.0, 0.1, 0.2):
        w = W.neue_welt(8, seed=11, p=p, gefahr_anteil=0.05)
        b = W.Belohnung(gamma=0.95, gefahr=2.0)
        assert np.allclose(L.politik_iteration(w, b).V, L.wertiteration(w, b).V, atol=1e-9)


def test_bewerte_gleich_eigener_wert_und_fremde_belohnung():
    w = W.neue_welt(8, seed=12, p=0.1)
    b = W.Belohnung(gamma=0.99)
    s = L.politik_iteration(w, b)
    assert np.allclose(L.bewerte(w, b, s.pi), s.V, atol=1e-9)
    # eine andere (wahre) Belohnung: nur Ziel +10: Wert der Politik ist die abgezinste Ankunftserwartung, positiv und höchstens 10
    wahr = W.Belohnung(schritt=0.0, ziel=10.0, gamma=0.99)
    v = L.bewerte(w, wahr, s.pi)
    assert 0 < v[w.start] <= 10.0 and v[w.start] <= L.politik_iteration(w, wahr).V[w.start] + 1e-9


def test_endlicher_horizont_konsistent():
    w = W.neue_welt(8, seed=13, p=0.1)
    b = W.Belohnung(gamma=1.0, horizont=60)
    Qs, V0 = L.rueckwaerts(w, b)
    pit = L.zeitpolitik(Qs)
    assert np.allclose(L.bewerte(w, b, pit), V0, atol=1e-9)
    # stationäre SSP-Lösung (gamma = 1, eigentlicher Start) gleicht dem sehr langen Horizont an
    lang = L.rueckwaerts(w, W.Belohnung(gamma=1.0), 600)[1]
    ssp = L.politik_iteration(w, W.Belohnung(gamma=1.0))
    assert abs(lang[w.start] - ssp.V[w.start]) < 1e-6


def test_gamma1_uneigentliche_politik_wird_abgelehnt():
    w = _flur()
    try:
        L.wert_stationaer(w, W.Belohnung(gamma=1.0), np.array([W.WEST, W.WEST, W.WEST]))
    except ValueError:
        return
    raise AssertionError("uneigentliche Politik nicht erkannt")


def test_lebensbonus_schwelle_formel():
    # c* = 1 + 10 (1 - gamma) / gamma (p = 0): knapp darunter geht der Roboter zum Ziel, knapp darüber nicht
    w = W.neue_welt(8, seed=14)
    g = 0.99
    cstar = 1 + 10 * (1 - g) / g
    for c, soll in ((cstar - 0.01, True), (cstar + 0.01, False)):
        s = L.politik_iteration(w, W.Belohnung(gamma=g).verschoben(c))
        assert (L.pfad(w, s.pi)[0][-1] == w.ziel) == soll


# ---------- Lerner ----------

def test_lerner_bitgleich_wiederholbar_und_stapelunabhaengig():
    ws = [W.neue_welt(6, seed=20 + i, p=0.1) for i in range(3)]
    b = W.Belohnung()
    r1 = Lr.lerne(ws, b, seed=9, max_episoden=60, stop=False)
    r2 = Lr.lerne(ws, b, seed=9, max_episoden=60, stop=False)
    assert np.array_equal(r1["Q"], r2["Q"])
    # Lauf 1 allein mit Nummer 1 gibt dieselbe Tabelle wie im Stapel (Schritt für Schritt bitgleich)
    r3 = Lr.lerne([ws[1]], b, seed=9, lauf_ids=[1], max_episoden=60, stop=False)
    S = ws[1].n
    assert np.array_equal(r1["Q"][1, :S], r3["Q"][0, :S])


def test_lerner_erreicht_zielguete_im_flur_und_zaehlt_abbrueche():
    w = _flur()
    r = Lr.lerne([w] * 5, W.Belohnung(gamma=0.9), seed=2, max_episoden=500)
    assert not r["zensiert"].any() and r["episoden"].max() < 100
    r = Lr.lerne([W.neue_welt(8, seed=3)], W.Belohnung(schritt=0.0), seed=2, max_episoden=3)
    assert r["zensiert"].all() and r["episoden"][0] == 3


def test_lerner_q0_funktion_und_zahl():
    w = W.neue_welt(6, seed=4)
    b = W.Belohnung()
    r = Lr.lerne([w], b, seed=1, q0=lambda ww, bb: -ww.manhattan, max_episoden=1, stop=False)
    assert r["Q"].shape[2] == 4
    r0 = Lr.lerne([w], b, seed=1, q0=0.0, max_episoden=0, stop=False)
    assert np.all(r0["Q"][0, :w.n] == 0.0)


def test_lerner_messlatte_mit_rutschen_exakt():
    # die ausgewertete Güte der optimalen Politik erreicht 100 % des Optimums
    w = W.neue_welt(7, seed=5, p=0.2)
    st = Lr.Stapel([w], W.Belohnung(), Lr.MESS_STANDARD)
    sol = L.politik_iteration(w, Lr.MESS_STANDARD)
    pi = np.zeros((1, st.Smax), dtype=np.int64)
    pi[0, :w.n] = sol.pi
    v = Lr._wert_start_stapel(st, np.array([0]), pi, Lr.MESS_STANDARD.gamma)
    assert abs(v[0] - sol.V[w.start]) < 1e-9


