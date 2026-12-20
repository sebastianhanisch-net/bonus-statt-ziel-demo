"""Zugriff auf die vorgerechneten Tabellen (bsz_vorgerechnet.json, erzeugt von tools/bsz_vorrechnen.py).

Die Tabellen sind Messungen mit den Funktionen dieser Demo (SplitMix64, Labyrinthe 10 × 10, γ = 0,99); die Tests rechnen Stichproben davon neu."""

import json
import os
from functools import lru_cache

import numpy as np

import bsz_constants as C

DATEI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bsz_vorgerechnet.json")


@lru_cache(maxsize=1)
def daten() -> dict:
    with open(DATEI, encoding="utf-8") as f:
        return json.load(f)


def _fl(liste) -> np.ndarray:
    """Liste mit null (keine Schwelle) als float-Array mit nan."""
    return np.array([np.nan if x is None else x for x in liste], dtype=float)


# ---------- Rampe ----------

def rampe(p: float) -> dict:
    d = daten()["rampe"][f"{float(p)}"]
    return dict(n=d["n"], b=np.array(d["b"]), ueber_tol=np.array(d["anteil_verlust_ueber_tol"]), ueber_klein=np.array(d["anteil_verlust_ueber_klein"]),
                ueber_gross=np.array(d["anteil_verlust_ueber_gross"]), aufgegeben=np.array(d["anteil_ziel_aufgegeben"]), mittlerer_verlust=np.array(d["mittlerer_verlust"]),
                stichprobe_verlust=np.array(d["stichprobe_verlust"]), stichprobe_pz=np.array(d["stichprobe_pz"]))


def rampe_wert(p: float, b: float, groesse: str) -> float:
    r = rampe(p)
    i = int(np.argmin(np.abs(r["b"] - b)))
    return float(r[groesse][i])


# ---------- Brücke ----------

def quantile(x: np.ndarray) -> dict:
    """Minimum, 10 %, Median, 90 %, Maximum der vorhandenen (nicht-nan) Werte und die Zahl der Labyrinthe ohne Schwelle."""
    ok = x[~np.isnan(x)]
    if len(ok) == 0:
        return dict(min=np.nan, p10=np.nan, median=np.nan, p90=np.nan, max=np.nan, keine=int(len(x)), n=int(len(x)))
    return dict(min=float(ok.min()), p10=float(np.percentile(ok, 10)), median=float(np.median(ok)), p90=float(np.percentile(ok, 90)), max=float(ok.max()),
                keine=int(len(x) - len(ok)), n=int(len(x)))


def bruecke(p: float, form: str) -> dict:
    d = daten()["bruecke"][f"{float(p)}"]["formen"][form]
    return dict(mu=d["mu"], formel=d["formel"], b_regret=_fl(d["b_regret"]), b_ziel=_fl(d["b_ziel"]), hi=d["hi"])


def bruecke_statistik(p: float, form: str) -> dict:
    d = bruecke(p, form)
    return dict(mu=d["mu"], formel=d["formel"], regret=quantile(d["b_regret"]), ziel=quantile(d["b_ziel"]))


def potenzial(p: float) -> dict:
    return daten()["bruecke"][f"{float(p)}"]["pot"]


# ---------- Station und Horizont ----------

def station() -> dict:
    return daten()["station"]


def horizont() -> dict:
    return daten()["horizont"]


# ---------- Lerner ----------

def lerner_ep() -> np.ndarray:
    return np.array(daten()["lerner_ep"])


def lerner_saetze(variante: str, p: float, einstellung: str) -> list:
    """Seedsätze, für die diese Einstellung gerechnet ist."""
    pre = f"{variante}|{float(p)}|{einstellung}|"
    return sorted(int(k.rsplit("|", 1)[1]) for k in daten()["lerner"] if k.startswith(pre))


def lerner_eintrag(variante: str, p: float, einstellung: str, satz: int) -> dict:
    return daten()["lerner"][f"{variante}|{float(p)}|{einstellung}|{satz}"]


def lerner_summe(variante: str, p: float, einstellung: str, saetze=None) -> dict:
    """Zusammenzählung über die Seedsätze (oder die genannten): Läufe, Läufe mit Schleife, Ziel gelernt, am Ende im Ziel, Verlauf und Mediane."""
    saetze = lerner_saetze(variante, p, einstellung) if saetze is None else list(saetze)
    es = [lerner_eintrag(variante, p, einstellung, s) for s in saetze]
    t95 = np.concatenate([np.array(e["t95"]) for e in es])
    tw = np.concatenate([np.array(e["tw"]) for e in es])

    def med(t):
        ok = t[t >= 0]
        return (float(np.median(ok)), float(np.percentile(ok, 10)), float(np.percentile(ok, 90))) if len(ok) else (np.nan, np.nan, np.nan)

    return dict(saetze=saetze, n=int(sum(e["n"] for e in es)), schleife=int((t95 >= 0).sum()), gelernt=int((tw >= 0).sum()), ende_ziel=int(sum(e["ende_ziel"] for e in es)),
                ende_kreist95=int(sum(e["ende_kreist95"] for e in es)), erst_ziel_dann_schleife=int(sum(e["erst_ziel_dann_schleife"] for e in es)),
                kreist=np.sum([e["kreist"] for e in es], axis=0), kreist95=np.sum([e["kreist95"] for e in es], axis=0),
                schleife_kum=np.sum([e["schleife_kum"] for e in es], axis=0), gelernt_kum=np.sum([e["gelernt_kum"] for e in es], axis=0),
                t95_median=med(t95), tw_median=med(tw), je_satz=[dict(satz=s, n=e["n"], schleife=int((np.array(e["t95"]) >= 0).sum()), ende_ziel=e["ende_ziel"]) for s, e in zip(saetze, es)])
