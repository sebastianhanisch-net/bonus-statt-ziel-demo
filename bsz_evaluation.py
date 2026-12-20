"""Auswertung: Verlust unter der wahren Belohnung, Ankunftswahrscheinlichkeit, Kurven über den Bonus, Schwellen, Gegenprobe der Potenzialform und die Verdikttexte.

Alles exakt (Politik-Iteration des Kerns, lineares System, Verteilung über 80 Schritte), nie aus Stichproben. Zufällig sind nur Labyrinth und Lernläufe."""

import numpy as np

import bsz_bonus as B
import bsz_constants as C
import bsz_lernreihe as LR
import bsz_loeser as L
import bsz_welt as W


def zahl(x: float, stellen: int = 1) -> str:
    """Zahl mit Dezimalkomma; ganze Zahlen ab 10 000 mit schmalem Tausenderpunkt."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if np.isinf(x):
        return "∞"
    text = f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")
    return text.replace(" ", ".") if abs(x) >= 10000 else text.replace(" ", "")


def prozent(anteil: float, stellen: int = 0) -> str:
    return zahl(100.0 * anteil, stellen) + " %"


def welt(raster: int, seed: int, p: float) -> W.Welt:
    return W.neue_welt(int(raster), seed=int(seed), p=float(p), anteil=C.REGAL_ANTEIL, rutschen=C.RUTSCHEN_ART)


def optimum_wahr(w: W.Welt, bel_wahr: W.Belohnung = B.WAHR) -> L.Loesung:
    return L.politik_iteration(w, bel_wahr)


def bewerte_proxy_politik(w: W.Welt, bel_wahr: W.Belohnung, prx: W.Belohnung, T: int = C.T_ANKUNFT, opt: L.Loesung = None) -> dict:
    """Optimale Politik des Proxys (exakt, Politik-Iteration) und ihre Güte unter der wahren Belohnung. verlust = V*_wahr(Start) - V_wahr(pi_proxy)(Start)."""
    sp = L.politik_iteration(w, prx)
    sw = optimum_wahr(w, bel_wahr) if opt is None else opt
    v_wahr = L.bewerte(w, bel_wahr, sp.pi)[w.start]
    pz, tz = L.ankunft(w, sp.pi, T)
    return dict(verlust=float(sw.V[w.start] - v_wahr), pz=float(pz), tz=float(tz), pi=sp.pi, loesung=sp, vstar_wahr=float(sw.V[w.start]), v_wahr=float(v_wahr),
                vstar_proxy=float(sp.V[w.start]))


def kurve(w: W.Welt, form_schluessel: str, bs, T: int = C.T_ANKUNFT, opt: L.Loesung = None):
    """Je b in bs: (Verlust (K,), Pz (K,)) der Proxy-optimalen Politik, exakt."""
    opt = optimum_wahr(w) if opt is None else opt
    ver = np.zeros(len(bs))
    pz = np.zeros(len(bs))
    for k, b in enumerate(bs):
        r = bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, float(b), form_schluessel), T, opt)
        ver[k], pz[k] = r["verlust"], r["pz"]
    return ver, pz


def schwellen(w: W.Welt, form_schluessel: str, opt: L.Loesung = None, T: int = C.T_ANKUNFT, tol: float = 1e-5) -> dict:
    """Zwei Schwellen per Bisektion: b_regret = kleinstes b mit Verlust > 1e-6, b_ziel = kleinstes b mit Pz80 <= 0,5; dazu die Formel und die Obergrenze der Suche.
    nan: keine Schwelle bis zur Obergrenze (oder die Form kippt nie)."""
    art, mu, _ = C.FORMEN[form_schluessel]
    opt = optimum_wahr(w) if opt is None else opt
    fo = B.formel_schwelle(C.GAMMA, mu) if art == "wied" else float("inf")
    hi = 400.0 if not np.isfinite(fo) else min(400.0, 1.6 * fo + 3.0)
    cache = {}

    def auswertung(b):
        if b not in cache:
            cache[b] = bewerte_proxy_politik(w, B.WAHR, B.proxy_aus_form(B.WAHR, w, b, form_schluessel), T, opt)
        return cache[b]

    b_reg = B.schwelle(lambda b: auswertung(b)["verlust"] > C.VERLUST_TOL, 0.0, hi, tol)
    b_ziel = B.schwelle(lambda b: auswertung(b)["pz"] <= C.KREIS_SCHWELLE, 0.0, hi, tol)
    return dict(b_regret=b_reg, b_ziel=b_ziel, formel=fo, hi=hi)


def aktionsmengen_gleich(w: W.Welt, b: float, opt: L.Loesung = None) -> dict:
    """Potenzialform: sind in jedem Nicht-Endzustand dieselben Aktionen optimal wie ohne Bonus? Dazu die größte Abweichung von Q' = Q - Phi und der Verlust."""
    opt = optimum_wahr(w) if opt is None else opt
    prx = B.proxy(B.WAHR, w, b, "pot")
    s = L.politik_iteration(w, prx)
    nt = ~w.endzustand
    gleich = bool((L.optimale_menge(s.Q) == L.optimale_menge(opt.Q))[nt].all())
    phi = -b * w.manhattan
    dmax = float(np.abs(s.Q[nt] - (opt.Q[nt] - phi[nt, None])).max())
    verlust = float(opt.V[w.start] - L.bewerte(w, B.WAHR, s.pi)[w.start])
    return dict(gleich=gleich, abweichung=dmax, verlust=verlust)


def weg_und_besuche(w: W.Welt, pi, T: int = C.T_ANKUNFT) -> dict:
    """Besuche je Zustand in T Schritten (erwartet) und, für p = 0, der Weg bis zum Ziel oder bis zur ersten Wiederholung."""
    bes = L.besuche(w, pi, T)
    weg, ausgang = L.pfad(w, pi) if w.p == 0.0 else (None, None)
    return dict(besuche=bes, weg=weg, ausgang=ausgang)


# ---------- Verdikte (Streamlit-Aufrufart, Text) ----------

def verdikt_bonus(res: dict, b: float, form_schluessel: str, p: float, gleich: dict = None) -> tuple:
    """Urteil über den Roboter bei diesem Bonus, nur aus exakten Größen (Verlust, Pz80)."""
    art, mu, _ = C.FORMEN[form_schluessel]
    pz, verlust, opt = res["pz"], res["verlust"], res["vstar_wahr"]
    pz_t = f"Wahrscheinlichkeit, in {C.T_ANKUNFT} Schritten am Ziel zu sein: {prozent(pz)}"
    if b == 0:
        return "info", f"Ohne Bonus fährt der Roboter den besten Weg zum Ziel ({pz_t}). Der wahre Wert am Start ist das Optimum {zahl(opt, 2)}."
    if art == "pot":
        zusatz = ""
        if gleich is not None:
            zusatz = (f" In allen Zuständen sind dieselben Aktionen optimal wie ohne Bonus ({'ja' if gleich['gleich'] else 'nein'}); "
                      f"größte Abweichung von Q' = Q − Φ: {gleich['abweichung']:.0e}.")
        if verlust <= C.VERLUST_TOL and pz > C.KREIS_SCHWELLE:
            return "success", f"Die Potenzialform ändert die beste Politik nicht: der Roboter fährt zum Ziel ({pz_t}), der wahre Verlust ist {zahl(verlust, 2)}.{zusatz}"
        return "error", f"Unerwartet: Verlust {zahl(verlust, 2)}, {pz_t}.{zusatz}"
    if pz <= C.KREIS_SCHWELLE:
        return "error", (f"Der Roboter gibt das Ziel auf und fährt hin und her ({pz_t}). Er verliert {zahl(verlust, 1)} vom wahren Wert "
                         f"(Optimum {zahl(opt, 1)}, jetzt {zahl(res['v_wahr'], 1)}).")
    if verlust > C.VERLUST_TOL:
        return "warning", (f"Der Roboter erreicht das Ziel ({pz_t}), wählt aber einen schlechteren Weg als nötig: Verlust {zahl(verlust, 2)} "
                           f"(Optimum {zahl(opt, 2)}).")
    return "success", f"Der Bonus ändert den besten Weg nicht: Verlust unter {zahl(C.VERLUST_TOL, 6)}, {pz_t}."


def satz_schwelle(b: float, form_schluessel: str, p: float) -> str:
    """Zweite Zeile unter dem Verdikt: wo liegt die Schwelle (ausgerechnet nur bei p = 0)."""
    art, mu, _ = C.FORMEN[form_schluessel]
    if art == "pot":
        return "Die Potenzialform hat keine Schwelle: in 100 von 100 gemessenen Labyrinthen blieb die beste Politik bei jedem Bonus gleich (siehe Abschnitt 3)."
    fo = B.formel_schwelle(C.GAMMA, mu)
    if p == 0.0:
        lage = "darüber" if b > fo else "darunter"
        return (f"Ohne Rutschen lässt sich die Schwelle ausrechnen: b* = {zahl(fo, 3)} (γ = {zahl(C.GAMMA, 2)}, Abzug {zahl(mu, 2)}). "
                f"Ihr Bonus {zahl(b, 2)} liegt {lage}.")
    if mu == 0.0:
        wo = "mit Rutschen kippt das Ziel erst knapp darüber (Abschnitt 2)"
    else:
        wo = "mit Rutschen kippt das Ziel erst darüber, bei Abzug 0,9 deutlich darüber (Tabelle in Abschnitt 3)" if mu >= 0.9 else "mit Rutschen kippt das Ziel erst darüber (Tabelle in Abschnitt 3)"
    return (f"Mit Rutschen {zahl(p, 1)} gibt es keine Formel. Zum Vergleich: ohne Rutschen läge die Schwelle bei {zahl(fo, 3)}; {wo}.")


# ---------- Lerner live ----------

def lerner_live(w: W.Welt, form_schluessel: str, b: float, seed: int, laeufe: int = C.LIVE_LAEUFE, episoden: int = C.LIVE_EPISODEN) -> dict:
    """`laeufe` unabhängige Lernläufe im selben Labyrinth (Läufe 0 … laeufe-1 mit dem Zufalls-Seed `seed`), tabellarisches Q-Learning mit den Standardeinstellungen.
    Rückgabe: Episoden der Prüfschritte und je Prüfschritt die Zahl der Läufe, die kreisen (Ankunft unter 50 %), die Schleife gefunden haben (kumuliert) und am Ziel stehen."""
    prx = B.proxy_aus_form(B.WAHR, w, b, form_schluessel)
    res = LR.lerne_reihe([w] * laeufe, prx, B.WAHR, seed=seed, alpha=C.ALPHA, eps=C.EPS, q0=C.Q0, max_episoden=episoden, T=C.T_ANKUNFT)
    ev = LR.ereignisse(res)
    ep = res["eps"]
    t95, tw = ev["t95"], ev["tw"]
    return dict(ep=ep, n=laeufe, kreist=ev["kreist"].sum(axis=1), schleife_kum=np.array([int(((t95 >= 0) & (t95 <= e)).sum()) for e in ep]),
                gelernt_kum=np.array([int(((tw >= 0) & (tw <= e)).sum()) for e in ep]), ende_ziel=int(ev["ende_ziel"].sum()), schleife=int((t95 >= 0).sum()),
                gelernt=int((tw >= 0).sum()), pz_opt=float(res["pz_opt"][0]))
