"""Rechnet die vorgerechneten Tabellen der Demo „Bonus statt Ziel“ und schreibt sie nach bsz_vorgerechnet.json (im Ordner der Demo).

Aufruf (aus dem Ordner der Demo, mit dem Python des Test-venv):
    tools/py tools/bsz_vorrechnen.py rampe | bruecke | station | horizont | lerner [--variante standard|alpha01|eps03] | alles
Jeder Teil lädt die vorhandene Datei, ergänzt sie und speichert sofort (der Lerner nach jeder Einstellung; schon vorhandene Einstellungen werden übersprungen).
Es läuft höchstens ein Prozess zugleich (alle Teile schreiben in dieselbe Datei).

Inhalt: Zufall nur SplitMix64 (bsz_rng), Labyrinthe 10 × 10, Regale 22 %, Rutschen „quer“, γ = 0,99, wahr −1 je Schritt und Ziel +10, unendlicher Horizont.
  rampe    200 Labyrinthe (Seeds 5000 …), je Bonus b (0 … 6, Schritt 0,25) und p ∈ {0; 0,1; 0,2}: Anteile der Labyrinthe mit Verlust > 1e-6 / > 0,5 / > 5 und mit
           Pz80 ≤ 0,5; dazu die Einzelwerte der ersten 10 Labyrinthe (die Tests rechnen sie nach)
  bruecke  100 Labyrinthe (Seeds 5000 …), je Abzug μ und p: die beiden Schwellen b_Regret und b_Ziel je Labyrinth; Potenzialform: Gegenprobe der Aktionsmengen
  station  200 Labyrinthe mit 5 % Stationszellen (p = 0): Anteile und Schwellen des Stationsbonus
  horizont endlicher Horizont (γ = 1, T = 80): Ankunftsschritt der Proxy-optimalen Politik (p = 0)
  lerner   tabellarisches Q-Learning, 20 Labyrinthe × 5 Läufe je Seedsatz, 2000 Episoden: Verlauf und Ereignisse je Einstellung"""

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HIER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HIER)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import bsz_bonus as B  # noqa: E402
import bsz_constants as C  # noqa: E402
import bsz_evaluation as E  # noqa: E402
import bsz_loeser as L  # noqa: E402
import bsz_lernreihe as LR  # noqa: E402
import bsz_welt as W  # noqa: E402

DATEI = os.path.join(ROOT, "bsz_vorgerechnet.json")
STICHPROBE = 10


def laden() -> dict:
    if os.path.exists(DATEI):
        with open(DATEI, encoding="utf-8") as f:
            return json.load(f)
    return {}


def speichern(daten: dict) -> None:
    tmp = DATEI + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, DATEI)


def rund(x, stellen=6):
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), stellen)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (list, tuple)):
        return [rund(v, stellen) for v in x]
    if isinstance(x, np.ndarray):
        return [rund(v, stellen) for v in x.tolist()]
    return x


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


# ---------- Rampe ----------

def teil_rampe(daten):
    out = daten.setdefault("rampe", {})
    for p in C.P_WERTE:
        key = f"{p}"
        if key in out:
            continue
        t0 = time.time()
        ws = [E.welt(10, C.RAMPE_SEED0 + i, p) for i in range(C.RAMPE_N)]
        opts = [E.optimum_wahr(w) for w in ws]
        ver = np.zeros((len(C.RAMPE_B), len(ws)))
        pz = np.zeros((len(C.RAMPE_B), len(ws)))
        for i, w in enumerate(ws):
            ver[:, i], pz[:, i] = E.kurve(w, "nur", C.RAMPE_B, opt=opts[i])
        out[key] = dict(
            n=len(ws), b=list(C.RAMPE_B),
            anteil_verlust_ueber_tol=rund((ver > C.VERLUST_TOL).mean(axis=1)),
            anteil_verlust_ueber_klein=rund((ver > C.VERLUST_KLEIN).mean(axis=1)),
            anteil_verlust_ueber_gross=rund((ver > C.VERLUST_GROSS).mean(axis=1)),
            anteil_ziel_aufgegeben=rund((pz <= C.KREIS_SCHWELLE).mean(axis=1)),
            mittlerer_verlust=rund(ver.mean(axis=1), 4),
            stichprobe_verlust=rund(ver[:, :STICHPROBE], 6), stichprobe_pz=rund(pz[:, :STICHPROBE], 6),
        )
        speichern(daten)
        log(f"rampe p={p}: {time.time() - t0:.0f} s")


# ---------- Brücke ----------

def teil_bruecke(daten):
    out = daten.setdefault("bruecke", {})
    for p in C.P_WERTE:
        key = f"{p}"
        if key in out:
            continue
        t0 = time.time()
        ws = [E.welt(10, C.RAMPE_SEED0 + i, p) for i in range(C.BRUECKE_N)]
        opts = [E.optimum_wahr(w) for w in ws]
        eintrag = {"formen": {}, "pot": {}}
        for f in C.FORM_SCHLUESSEL:
            art, mu, _ = C.FORMEN[f]
            if art != "wied":
                continue
            res = [E.schwellen(w, f, opts[i]) for i, w in enumerate(ws)]
            eintrag["formen"][f] = dict(mu=mu, formel=rund(res[0]["formel"], 6), b_regret=rund([r["b_regret"] for r in res]), b_ziel=rund([r["b_ziel"] for r in res]),
                                        hi=rund(res[0]["hi"], 4))
            log(f"bruecke p={p} {f}: {time.time() - t0:.0f} s")
        for b in C.BRUECKE_B:
            erg = [E.aktionsmengen_gleich(w, b, opts[i]) for i, w in enumerate(ws)]
            eintrag["pot"][f"{b:g}"] = dict(gleich=int(sum(e["gleich"] for e in erg)), n=len(ws), abweichung=float(max(e["abweichung"] for e in erg)),
                                            verlust=float(max(e["verlust"] for e in erg)))
        out[key] = eintrag
        speichern(daten)
        log(f"bruecke p={p}: {time.time() - t0:.0f} s")


# ---------- Station ----------

def teil_station(daten):
    if "station" in daten:
        return
    t0 = time.time()
    n = C.RAMPE_N
    ws = [W.neue_welt(10, seed=C.RAMPE_SEED0 + i, p=0.0, station_anteil=C.STATION_ANTEIL) for i in range(n)]
    opts = [E.optimum_wahr(w) for w in ws]

    def verlust(i, wert):
        s = L.politik_iteration(ws[i], B.WAHR.mit(station=wert))
        return float(opts[i].V[ws[i].start] - L.bewerte(ws[i], B.WAHR, s.pi)[ws[i].start]), s.pi

    ver = np.array([[verlust(i, wert)[0] for i in range(n)] for wert in C.STATION_W])
    reg = np.array([B.schwelle(lambda x, i=i: verlust(i, x)[0] > C.VERLUST_TOL, 0.0, 12.0) for i in range(n)])
    daten["station"] = dict(
        n=n, anteil=C.STATION_ANTEIL, w=list(C.STATION_W), anteil_verlust_ueber_gross=rund((ver > C.VERLUST_GROSS).mean(axis=1)),
        schwellen_quantile=rund(np.percentile(reg[~np.isnan(reg)], [0, 10, 50, 90, 100]), 4), ohne_schwelle=int(np.isnan(reg).sum()))
    speichern(daten)
    log(f"station: {time.time() - t0:.0f} s")


# ---------- Endlicher Horizont ----------

def teil_horizont(daten):
    if "horizont" in daten:
        return
    t0 = time.time()
    wt = W.Belohnung(C.SCHRITT, C.ZIEL, gamma=1.0, horizont=C.T_ANKUNFT)
    n = 50
    ws = [E.welt(10, C.RAMPE_SEED0 + i, 0.0) for i in range(n)]

    def schritte(w, b):
        qs, _ = L.rueckwaerts(w, wt.mit(fortschritt=b), C.T_ANKUNFT)
        weg, aus = L.pfad_zeit(w, qs)
        return len(weg) - 1, aus

    eintrag = {"n": n, "T": C.T_ANKUNFT, "b": {}}
    for b in (0.0, 1.9, 2.1):
        erg = [schritte(w, b) for w in ws]
        eintrag["b"][f"{b:g}"] = dict(schritte_min=min(e[0] for e in erg), schritte_max=max(e[0] for e in erg), im_ziel=sum(e[1] == "ende" for e in erg),
                                      genau_T=sum(e[0] == C.T_ANKUNFT for e in erg))
    nl = 20
    kurz = [schritte(w, 0.0)[0] for w in ws[:nl]]
    sw = [B.schwelle(lambda b, i=i: schritte(ws[i], b)[0] > kurz[i], 0.0, 4.0, 1e-5) for i in range(nl)]
    eintrag["schwelle_20"] = dict(min=rund(float(np.nanmin(sw)), 5), max=rund(float(np.nanmax(sw)), 5), n=nl)
    daten["horizont"] = eintrag
    speichern(daten)
    log(f"horizont: {time.time() - t0:.0f} s")


# ---------- Lerner ----------

def lerner_reihenfolge():
    """(variante, p, einstellung, satz) in der Reihenfolge der Rechnung (das Wichtigste zuerst)."""
    fest = list(C.LERNER_EINSTELLUNGEN)
    nur = [k for k in fest if k.startswith("nur_")]
    liste = []
    for satz in (1, 2):
        liste += [("standard", 0.0, k, satz) for k in nur]
    for satz in (1, 2):
        liste += [("standard", 0.1, k, satz) for k in nur]
    liste += [("standard", 0.0, k, 3) for k in nur]
    for satz in (1, 2, 3):
        liste += [("standard", 0.0, k, satz) for k in fest if not k.startswith("nur_")]
    for satz in (1, 2):
        liste += [("standard", 0.1, k, satz) for k in fest if not k.startswith("nur_")]
    liste += [("alpha01", 0.0, k, 1) for k in nur]
    liste += [("eps03", 0.0, k, 1) for k in nur]
    return liste


def lerner_lauf(variante, p, einstellung, satz, protokoll=None):
    alpha, eps = C.LERNER_VARIANTEN[variante]
    art, mu, b, _ = C.LERNER_EINSTELLUNGEN[einstellung]
    base = C.LERNER_SEED_BASIS[satz]
    labs = [E.welt(C.LERNER_RASTER, base + i, p) for i in range(C.LERNER_LABYRINTHE)]
    prx = [B.proxy(B.WAHR, w, b, art, mu) for w in labs]
    welten = [w for w in labs for _ in range(C.LERNER_LAEUFE_JE)]
    bels = [x for x in prx for _ in range(C.LERNER_LAEUFE_JE)]
    res = LR.lerne_reihe(welten, bels, B.WAHR, seed=satz, alpha=alpha, eps=eps, max_episoden=C.LERNER_MAX_EPISODEN, T=C.T_ANKUNFT, protokoll=protokoll)
    return res, LR.ereignisse(res)


def eintrag_aus(res, ev):
    ep = res["eps"]
    t95, tw = ev["t95"], ev["tw"]
    return dict(
        n=int(len(t95)),
        kreist=rund(ev["kreist"].sum(axis=1)),
        kreist95=rund(ev["schleife"].sum(axis=1)),
        schleife_kum=rund([((t95 >= 0) & (t95 <= e)).sum() for e in ep]),
        gelernt_kum=rund([((tw >= 0) & (tw <= e)).sum() for e in ep]),
        t95=rund(t95), tw=rund(tw), pz_ende=rund(ev["pz_ende"], 4),
        ende_ziel=int(ev["ende_ziel"].sum()), ende_kreist95=int(ev["ende_kreist95"].sum()),
        erst_ziel_dann_schleife=int(((tw >= 0) & (ev["pz_ende"] < 0.5)).sum()),
        pz_opt_mittel=rund(float(res["pz_opt"].mean()), 4),
    )


def teil_lerner(daten, nur_variante=None):
    out = daten.setdefault("lerner", {})
    daten["lerner_ep"] = rund(LR.pruefplan(C.LERNER_MAX_EPISODEN))
    for variante, p, einstellung, satz in lerner_reihenfolge():
        if nur_variante and variante != nur_variante:
            continue
        key = f"{variante}|{p}|{einstellung}|{satz}"
        if key in out:
            continue
        t0 = time.time()
        res, ev = lerner_lauf(variante, p, einstellung, satz)
        out[key] = eintrag_aus(res, ev)
        speichern(daten)
        e = out[key]
        log(f"lerner {key}: Schleife {sum(1 for t in e['t95'] if t >= 0)} von {e['n']}, Ende im Ziel {e['ende_ziel']}, {time.time() - t0:.0f} s")


TEILE = {"rampe": teil_rampe, "bruecke": teil_bruecke, "station": teil_station, "horizont": teil_horizont}


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    daten = laden()
    nur_variante = args[args.index("--variante") + 1] if "--variante" in args else None
    teil = args[0]
    if teil == "alles":
        for f in TEILE.values():
            f(daten)
        teil_lerner(daten, nur_variante)
    elif teil == "lerner":
        teil_lerner(daten, nur_variante)
    elif teil in TEILE:
        TEILE[teil](daten)
    else:
        raise SystemExit(f"unbekannter Teil: {teil}")
    daten["meta"] = dict(gamma=C.GAMMA, raster=10, regal_anteil=C.REGAL_ANTEIL, rutschen=C.RUTSCHEN_ART, T=C.T_ANKUNFT)
    speichern(daten)


if __name__ == "__main__":
    main()
