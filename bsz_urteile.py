"""Verdikt- und Erklärsätze, die aus den vorgerechneten Tabellen entstehen (jede Zahl im Satz kommt aus bsz_vorgerechnet.json und wird zur Laufzeit eingesetzt).

Ein Satz sagt nur, was die Tabelle für die genannten Voraussetzungen zeigt (Labyrinthe 10 × 10, γ = 0,99, Zahl der Labyrinthe und Läufe stehen daneben)."""

import numpy as np

import bsz_bonus as B
import bsz_constants as C
import bsz_vorgerechnet as V
from bsz_evaluation import prozent, zahl


def _anteil(p: float, b: float, groesse: str) -> float:
    return V.rampe_wert(p, b, groesse)


# ---------- Abschnitt 2: Rampe oder Sprung ----------

def rampe_satz(p: float) -> tuple:
    """Urteil über die vorgerechnete Kurve: ein Sprung (p = 0) oder zwei Stufen (p > 0)."""
    n = V.rampe(p)["n"]
    fo = B.formel_schwelle(C.GAMMA)
    if p == 0.0:
        return "info", (f"Ohne Rutschen springt es in allen {n} Labyrinthen an derselben Stelle: bei Bonus 2 weicht keines vom besten Weg ab ({prozent(_anteil(p, 2.0, 'ueber_tol'))}), "
                        f"bei Bonus 2,25 alle ({prozent(_anteil(p, 2.25, 'ueber_tol'))}, Verlust über {zahl(C.VERLUST_GROSS, 0)} in {prozent(_anteil(p, 2.25, 'ueber_gross'))}). "
                        f"Die Formel sagt {zahl(fo, 3)} voraus.")
    return "info", (f"Mit Rutschen {zahl(p, 1)} (die {n} Labyrinthe weichen in zwei Stufen ab): Die **kleine Abweichung** (andere Wege, Verlust unter {zahl(C.VERLUST_KLEIN, 1)}) beginnt früh: "
                    f"schon bei Bonus 1 weicht der Roboter in {prozent(_anteil(p, 1.0, 'ueber_tol'))} der Labyrinthe vom besten Weg ab (bei Bonus 0,25 in {prozent(_anteil(p, 0.25, 'ueber_tol'))}), "
                    f"mit Verlust über {zahl(C.VERLUST_KLEIN, 1)} in {prozent(_anteil(p, 1.0, 'ueber_klein'))}. "
                    f"Das **Aufgeben des Ziels** bleibt ein Sprung knapp über {zahl(fo, 3)}: bei Bonus 2 gibt es kein Labyrinth ({prozent(_anteil(p, 2.0, 'aufgegeben'))}), "
                    f"bei 2,25 {prozent(_anteil(p, 2.25, 'aufgegeben'))} (Verlust über {zahl(C.VERLUST_GROSS, 0)}: {prozent(_anteil(p, 2.25, 'ueber_gross'))}), bei 2,5 {prozent(_anteil(p, 2.5, 'aufgegeben'))}.")


# ---------- Abschnitt 3: Abzug und Potenzialform ----------

def bruecke_zeilen(p: float, live: dict = None) -> list:
    """Tabellenzeilen: Abzug, Formel (p = 0), gemessene Schwellen über die Labyrinthe, dieses Labyrinth."""
    zeilen = []
    for f in C.FORM_SCHLUESSEL:
        art, mu, name = C.FORMEN[f]
        if art != "wied":
            continue
        s = V.bruecke_statistik(p, f)
        z, r = s["ziel"], s["regret"]
        ziel_text = f"{zahl(z['median'], 3)} ({zahl(z['min'], 3)} bis {zahl(z['max'], 3)})" + (f", bei {z['keine']} keine bis zur Suchgrenze" if z["keine"] else "")
        reg_text = f"{zahl(r['median'], 3)} ({zahl(r['min'], 3)} bis {zahl(r['max'], 3)})"
        zeilen.append({"Abzug μ": zahl(mu, 2), "Formel b* (ohne Rutschen)": zahl(s["formel"], 3), "Ziel aufgegeben ab b (Median, Spanne)": ziel_text,
                       "kleine Abweichung ab b (Median, Spanne)": reg_text, "dieses Labyrinth: Ziel aufgegeben ab b": zahl(live[f], 3) if live and f in live else "–"})
    return zeilen


def bruecke_satz() -> str:
    fo0, fo9 = B.formel_schwelle(C.GAMMA, 0.0), B.formel_schwelle(C.GAMMA, 0.9)
    grenze = C.GAMMA ** 2 + C.GAMMA - 1.0
    return (f"**Je weniger das Wegfahren kostet, desto früher kippt es.** Ohne Abzug liegt die Schwelle bei {zahl(fo0, 3)}, mit Abzug 0,5 bei {zahl(B.formel_schwelle(C.GAMMA, 0.5), 3)}, "
            f"mit Abzug 0,9 immer noch bei {zahl(fo9, 2)} (das {zahl(fo9 / fo0, 1)}-Fache). Erst ab μ = γ² + γ − 1 = {zahl(grenze, 4)} sagt die Formel „keine Schwelle“; "
            f"Abzüge über 0,9 sind hier nicht gemessen. **Nur die Potenzialform kippt nie.**")


def potenzial_satz(p: float) -> str:
    d = V.potenzial(p)
    bs = sorted(d, key=float)
    n = d[bs[0]]["n"]
    alle = all(d[b]["gleich"] == d[b]["n"] for b in bs)
    return (f"Gemessen in {n} Labyrinthen (Rutschen {zahl(p, 1)}, Bonus {', '.join(b.replace('.', ',') for b in bs)}): "
            + ("in jedem sind in allen Zuständen dieselben Aktionen optimal wie ohne Bonus. " if alle else "nicht in allen Labyrinthen dieselben Aktionen. ")
            + f"Größte Abweichung von Q' = Q − Φ: {max(d[b]['abweichung'] for b in bs):.0e}, größter Verlust am wahren Wert: {max(d[b]['verlust'] for b in bs):.0e}.")


# ---------- Abschnitt 4: Lerner ----------

def lerner_ueber_schwelle(einstellung: str) -> bool:
    art, mu, b, _ = C.LERNER_EINSTELLUNGEN[einstellung]
    return art == "wied" and b > B.formel_schwelle(C.GAMMA, mu)


def schleife_dann_ziel(variante: str = "standard", p: float = 0.0) -> int:
    """Läufe über der Schwelle, die die Schleife irgendwann gefunden haben und am Ende doch wieder im Ziel stehen (Ankunft mindestens 50 %), über alle gerechneten Seedsätze."""
    n = 0
    for e in C.LERNER_EINSTELLUNGEN:
        if not lerner_ueber_schwelle(e):
            continue
        for satz in V.lerner_saetze(variante, p, e):
            eintrag = V.lerner_eintrag(variante, p, e, satz)
            n += sum(1 for t, pz in zip(eintrag["t95"], eintrag["pz_ende"]) if t >= 0 and pz >= C.KREIS_SCHWELLE)
    return n


def lerner_urteil(p: float, einstellung: str, variante: str = "standard") -> tuple:
    """Urteil über die vorgerechneten Läufe dieser Einstellung. Die Zahl gefundener Schleifen steht nur je Seedsatz (als Spanne der Sätze), nie als Summe."""
    s = V.lerner_summe(variante, p, einstellung)
    s0 = V.lerner_summe(variante, p, "nur_0")
    art, mu, b, name = C.LERNER_EINSTELLUNGEN[einstellung]
    n, n_je = s["n"], s["je_satz"][0]["n"]
    je_satz = " / ".join(str(e["schleife"]) for e in s["je_satz"])
    med_w, med_0 = s["tw_median"][0], s0["tw_median"][0]
    teil_ziel = f"am Ende stehen {s['ende_ziel']} von {n} Läufen im Ziel"
    gut = "höchstens 5 % (des Betrags) unter dem besten wahren Wert"
    vergleich = f"ohne Bonus {s0['gelernt']} von {s0['n']} Läufen, Median {zahl(med_0, 0)} Episoden"
    if art == "pot":
        return "success", (f"{name}: die beste Politik ändert sich nicht, der Roboter muss das Ziel aber erst lernen: {s['gelernt']} von {n} Läufen kommen {gut} "
                           f"(Median {zahl(med_w, 0)} Episoden; {vergleich}); {teil_ziel}.")
    if b == 0:
        return "info", (f"Ohne Bonus lernen {s['gelernt']} von {n} Läufen das Ziel ({gut}), im Median nach {zahl(med_w, 0)} Episoden; {teil_ziel}.")
    if lerner_ueber_schwelle(einstellung):
        lo, hi = min(e["schleife"] for e in s["je_satz"]), max(e["schleife"] for e in s["je_satz"])
        return "error", (f"Über der Schwelle findet der Roboter die Schleife je nach Seedsatz in {lo} bis {hi} von je {n_je} Läufen (je Seedsatz {je_satz}; "
                         f"Median {zahl(s['t95_median'][0], 0)} Episoden bei den Läufen, die sie finden); {teil_ziel}.")
    rest = n - s["ende_ziel"]
    schneller = s["gelernt"] >= s0["gelernt"] and med_w < med_0
    kopf = "Unter der Schwelle lernt der Roboter das Ziel hier schneller" if schneller else "Unter der Schwelle ändert der Bonus den besten Weg nicht, das Lernen ist aber nicht verlässlich schneller"
    return ("success" if schneller and rest == 0 else "warning"), (f"{kopf}: {s['gelernt']} von {n} Läufen lernen das Ziel (Median {zahl(med_w, 0)} Episoden; {vergleich}); "
                                                                  f"{teil_ziel}" + ("." if rest == 0 else f", {rest} Läufe nicht."))


def spannen_zeilen(bs=(2.5, 3.0, 5.0)) -> list:
    """Läufe mit Schleife je 100 Läufe (je Seedsatz) und am Ende im Ziel, je Rutschen und Lernereinstellung."""
    zeilen = []
    for variante, p in (("standard", 0.0), ("standard", 0.1), ("alpha01", 0.0), ("eps03", 0.0)):
        alpha, eps = C.LERNER_VARIANTEN[variante]
        zeile = {"Rutschen p": zahl(p, 1), "α": zahl(alpha, 1), "ε": zahl(eps, 1)}
        for b in bs:
            e = f"nur_{b:g}"
            if not V.lerner_saetze(variante, p, e):
                continue
            s = V.lerner_summe(variante, p, e)
            zeile[f"Bonus {zahl(b, 1)}: Schleife (je Seedsatz)"] = " / ".join(str(x["schleife"]) for x in s["je_satz"])
            zeile[f"Bonus {zahl(b, 1)}: am Ende im Ziel"] = f"{s['ende_ziel']} von {s['n']}"
        zeilen.append(zeile)
    return zeilen


def lerner_spanne(p: float, bs=(2.5, 3.0, 5.0), varianten=("standard", "alpha01", "eps03")) -> dict:
    """Kleinster und größter Anteil gefundener Schleifen je 100 Läufe und Zahl der Läufe am Ende im Ziel, über alle gerechneten Seedsätze und Einstellungen."""
    anteile, ende, n = [], 0, 0
    for variante in varianten:
        for b in bs:
            e = f"nur_{b:g}"
            for satz in V.lerner_saetze(variante, p, e):
                eintrag = V.lerner_eintrag(variante, p, e, satz)
                anteile.append(sum(1 for t in eintrag["t95"] if t >= 0) / eintrag["n"])
                ende += eintrag["ende_ziel"]
                n += eintrag["n"]
    return dict(min=min(anteile), max=max(anteile), ende_ziel=ende, n=n, zeilen=len(anteile))
