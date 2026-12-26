"""Bonus statt Ziel - warum fährt der Roboter im Kreis? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück der Reihe „Reward Design: Die Belohnung ist die Stellschraube“. Ein Bonus für „näher am Ziel“ ersetzt ab einer scharfen Schwelle das Ziel; dieselbe Belohnung als
Potenzialdifferenz ist harmlos; mit Rutschen wird aus dem Sprung zum Teil eine Rampe; der Lerner kommt über der Schwelle ohne Rutschen am Ende nicht mehr ans Ziel.

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einem Thread: muss vor dem ersten numpy-Import stehen (Setzen danach wirkt nicht; gemessen: sonst bis 500-fach langsamer)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

import bsz_bonus as B  # noqa: E402
import bsz_constants as C  # noqa: E402
import bsz_evaluation as E  # noqa: E402
import bsz_loeser as L  # noqa: E402
import bsz_urteile as U  # noqa: E402
import bsz_visualization as Vis  # noqa: E402
import bsz_vorgerechnet as V  # noqa: E402
from bsz_evaluation import prozent, zahl  # noqa: E402
from bsz_layout import dunkles_design, kopf_css  # noqa: E402
from bsz_presets import (  # noqa: E402
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Bonus statt Ziel (Reward Design) – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=8)
def _welt(raster, seed, p):
    return E.welt(raster, seed, p)


@st.cache_resource(show_spinner=False, max_entries=8)
def _optimum(raster, seed, p):
    return E.optimum_wahr(_welt(raster, seed, p))


@st.cache_data(show_spinner=False, max_entries=16)
def _kurve(raster, seed, p, form):
    bs = np.array(C.RAMPE_B)
    return E.kurve(_welt(raster, seed, p), form, bs, opt=_optimum(raster, seed, p))


@st.cache_data(show_spinner=False, max_entries=8)
def _schwellen_live(raster, seed, p):
    """Die Schwelle „Ziel aufgegeben“ in diesem Labyrinth für jede Form mit Abzug (Bisektion)."""
    w, opt = _welt(raster, seed, p), _optimum(raster, seed, p)
    return {f: E.schwellen(w, f, opt)["b_ziel"] for f in C.FORM_SCHLUESSEL if C.FORMEN[f][0] == "wied"}


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in bsz_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔁 Bonus statt Ziel: Warum fährt der Roboter im Kreis?")
st.markdown(
    """
Ein Lagerroboter soll durch ein Labyrinth aus Regalen zum **Ziel** oben rechts fahren. Jeder Schritt kostet 1, das Ziel bringt 10: das ist die **wahre Belohnung**. Weil das Ziel weit weg ist,
bekommt der Roboter zusätzlich einen **Bonus** für jeden Schritt, der ihn näher ans Ziel bringt.

**Die Frage dieser Demo: Ich belohne den Roboter fürs Näherkommen. Warum fährt er dann im Kreis?** Die Kurzfassung: Näherkommen lässt sich wiederholen, wenn man zwischendurch wegfährt.
Ab einer scharfen **Schwelle** bringt es mehr, den Bonus immer wieder einzusammeln, als das Ziel zu nehmen. Derselbe Bonus als **Potenzialdifferenz** (er zählt auch rückwärts, Abschnitt 3) ändert
in allen gemessenen Fällen nichts am besten Weg.

Weiter unten: **Wo kippt es?**, **Was kostet das Wegfahren?**, **Findet der Lerner die Schleife?**, ein **🧮 Beispiel von Hand**, **📚 Mehr für Fachleute**, **🚧 Wo die Annahmen enden** und
**📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bonus-schleife-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter fährt durch ein Labyrinth aus Regalen von unten links zum **Ziel** oben rechts. Jeder Schritt kostet etwas, das Ziel bringt etwas. Weil das Ziel weit weg ist, bekommt er zusätzlich einen **Bonus** für jeden Schritt, der ihn näher heranbringt.

Das Problem: Wer wegfahren und wieder näherkommen kann, sammelt den Bonus mehrfach ein. Ist der Bonus groß genug, ersetzt er das Ziel, und der Roboter kreist. Die Demo zeigt, ab welchem Bonus das passiert, was ein Abzug fürs Wegfahren ändert, warum derselbe Bonus harmlos bleibt, wenn er auch rückwärts zählt, und ob ein lernender Roboter die Schleife findet.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/bonus-schleife-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        f"""
1. **Das Labyrinth** (Seitenleiste): Raster 6 × 6 bis 14 × 14 mit {prozent(C.REGAL_ANTEIL)} Regalen, Start unten links, Ziel oben rechts. Mit Wahrscheinlichkeit **p** („Rutschen“) fährt der Roboter quer zur
   gewählten Richtung, nie rückwärts. Die vorgerechneten Tabellen gelten für 10 × 10.
2. **Zwei Belohnungen:** die wahre (−1 je Schritt, +10 im Ziel, spätere Belohnungen zählen mit Faktor {zahl(C.GAMMA, 2)} je Schritt weniger) und die des Roboters, also die wahre plus der **Bonus b** für jeden Schritt,
   der den Abstand zum Ziel (Zeilen- plus Spaltenunterschied) verkleinert. In den Abschnitten 1 bis 3 wählt der Roboter, was bei seiner Belohnung am meisten bringt (exakt ausgerechnet, ohne Lernen).
3. **Der Maßstab:** der **Verlust** ist der wahre Wert des besten Wegs minus der wahre Wert des Wegs, den der Roboter wählt. Als **„gibt das Ziel auf“** zählt, wenn er das Ziel in {C.T_ANKUNFT} Schritten
   mit höchstens {prozent(C.KREIS_SCHWELLE)} Wahrscheinlichkeit erreicht. Bei Gleichstand fährt er zuerst nach Norden, dann Osten, Süden, Westen.
4. **Abschnitt 4** lässt den Roboter lernen (tabellarisches Q-Learning); dort sind die Läufe vorgerechnet und 20 Läufe live nachrechenbar.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🏭 Labyrinth")
    raster = st.slider("Raster (Zeilen = Spalten)", *bounds("raster_slider"), key="raster_slider", help="Größe des Labyrinths. Die vorgerechneten Tabellen gelten für 10 × 10.")
    p = st.select_slider("Rutschen p", options=list(C.P_WERTE), format_func=lambda x: zahl(x, 1), key="p_slider",
                         help="Mit dieser Wahrscheinlichkeit fährt der Roboter quer zur gewählten Richtung (nie rückwärts). 0, 0,1 und 0,2 sind gemessen.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt die Regale. Seed 5000 ist das Labyrinth aller Beispiele in Abschnitt 1.")
    st.button("🎲 Neues Labyrinth", width="stretch", on_click=randomize_seed)
    st.header("🎁 Bonus")
    b = st.slider("Bonus b für „näher am Ziel“", *bounds("b_slider"), step=C.B_SCHRITT, key="b_slider",
                  help="Einheit: Schrittkosten = 1. Ohne Rutschen kippt der Roboter bei b = 2,236 (nur Näherkommen).")
    form = st.selectbox("Form des Bonus", options=list(C.FORM_SCHLUESSEL), format_func=lambda f: C.FORMEN[f][2], key="form_select",
                        help="Nur Näherkommen: Wegfahren kostet nichts. Mit Abzug: Wegfahren zahlt den Bruchteil μ des Bonus zurück. Potenzialdifferenz: der Bonus zählt auch rückwärts.")

sync_query_params({"raster_slider": int(raster), "p_slider": float(p), "seed_input": int(seed), "b_slider": float(b), "form_select": form})

raster, seed, p, b = int(raster), int(seed), float(p), float(b)
welt = _welt(raster, seed, p)
opt = _optimum(raster, seed, p)
art, mu, form_name = C.FORMEN[form]
formel = B.formel_schwelle(C.GAMMA, mu) if art == "wied" else float("inf")

# --- 1. Der Roboter und sein Bonus --------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Der Roboter und sein Bonus")
st.caption(f"Frage: Wohin fährt der Roboter, wenn er den Bonus {zahl(b, 2)} bekommt? Form: {form_name}. Labyrinth {raster} × {raster}, Zufalls-Seed {seed}, Rutschen {zahl(p, 1)}.")
prx = B.proxy_aus_form(B.WAHR, welt, b, form)
res = E.bewerte_proxy_politik(welt, B.WAHR, prx, opt=opt)
gleich = E.aktionsmengen_gleich(welt, b, opt) if art == "pot" and b > 0 else None
info = E.weg_und_besuche(welt, res["pi"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Wahrer Wert am Start", zahl(res["v_wahr"], 2), delta=f"bester Weg: {zahl(res['vstar_wahr'], 2)}", delta_color="off")
m2.metric(f"Am Ziel nach {C.T_ANKUNFT} Schritten", prozent(res["pz"]), delta="Wahrscheinlichkeit", delta_color="off")
m3.metric("Verlust", zahl(res["verlust"], 2), delta="bester Weg minus Roboter", delta_color="off")
if art == "wied" and p == 0.0:
    m4.metric("Schwelle b* (ausgerechnet)", zahl(formel, 3), delta=("Bonus liegt darüber" if b > formel else "Bonus liegt darunter"), delta_color="off")
elif art == "wied":
    m4.metric("Schwelle b*", "keine Formel", delta=f"ohne Rutschen läge sie bei {zahl(formel, 3)}", delta_color="off")
else:
    m4.metric("Schwelle b*", "keine", delta="Potenzialform kippt nie", delta_color="off")

spalte_bild, spalte_text = st.columns([3, 2])
with spalte_bild:
    titel = "Weg des Roboters (rote Linie) und Besuche" if p == 0.0 else "Besuche des Roboters (erwartet) bei Rutschen"
    st.plotly_chart(Vis.build_labyrinth(welt, info["besuche"], info["weg"], titel), width="stretch", key="labyrinth")
with spalte_text:
    verdikt_art, verdikt_text = E.verdikt_bonus(res, b, form, p, gleich)
    getattr(st, verdikt_art)(verdikt_text)
    st.markdown(E.satz_schwelle(b, form, p))
    if p == 0.0 and info["ausgang"] == "kreis":
        st.markdown("Der Roboter kommt nicht an: sein Weg läuft im Kreis (die Zellen mit den meisten Besuchen).")
    st.caption(f"Farbe: wie oft der Roboter in {C.T_ANKUNFT} Schritten auf einer Zelle steht (Mittel über das Rutschen; der Start zählt als Besuch). Grau: Regale und nicht erreichbare Zellen. "
               "S = Start, Z = Ziel.")

st.markdown("---")

# --- 2. Wo kippt es? -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## 2️⃣ Wo kippt es?")
st.caption("Frage: Ab welchem Bonus gibt der Roboter das Ziel auf, und kippt es überall an derselben Stelle? Links dieses Labyrinth (live), darunter viele Labyrinthe (vorgerechnet).")
bs = np.array(C.RAMPE_B)
ver, pz = _kurve(raster, seed, p, form)
st.plotly_chart(Vis.build_kurve(bs, ver, pz, b, formel if art == "wied" else None, p), width="stretch", key="kurve")
st.caption(f"Live für dieses Labyrinth und die gewählte Form, Bonus 0 bis 6 in Schritten von {zahl(C.B_SCHRITT, 2)}. Der Verlust ist in Einheiten des wahren Werts (Schrittkosten 1).")

st.markdown("**Und in vielen Labyrinthen?**")
r = V.rampe(p)
st.plotly_chart(Vis.build_rampe(r, p, B.formel_schwelle(C.GAMMA) if p == 0.0 else None), width="stretch", key="rampe")
st.caption(f"Vorgerechnet: {r['n']} Labyrinthe 10 × 10 (Zufalls-Seeds {C.RAMPE_SEED0} bis {C.RAMPE_SEED0 + r['n'] - 1}), Form „nur Näherkommen“, Rutschen {zahl(p, 1)}. "
           "Gerechnet mit tools/bsz_vorrechnen.py; die Tests rechnen die ersten 10 Labyrinthe nach.")
rampe_art, rampe_text = U.rampe_satz(p)
getattr(st, rampe_art)(rampe_text)

st.markdown("---")

# --- 3. Dasselbe, anders gebaut ------------------------------------------------------------------------------------------------------------------

st.markdown("## 3️⃣ Dasselbe, anders gebaut: Was kostet das Wegfahren?")
st.caption("Frage: Was ändert sich, wenn das Wegfahren etwas kostet, und was, wenn der Bonus als Potenzialdifferenz gebaut ist?")
live = _schwellen_live(raster, seed, p)
punkte = []
for f in C.FORM_SCHLUESSEL:
    if C.FORMEN[f][0] == "wied":
        punkte.append(dict(mu=C.FORMEN[f][1], **V.bruecke_statistik(p, f)["ziel"]))
live_punkte = [dict(mu=C.FORMEN[f][1], b=v) for f, v in live.items() if np.isfinite(v)]
mu_gitter = np.linspace(0.0, C.GAMMA ** 2 + C.GAMMA - 1.0 - 0.0015, 120)
st.plotly_chart(Vis.build_bruecke(mu_gitter, [B.formel_schwelle(C.GAMMA, m) for m in mu_gitter], punkte, live_punkte, p, C.GAMMA ** 2 + C.GAMMA - 1.0), width="stretch", key="bruecke")
st.caption(f"Linie: Formel (ohne Rutschen). Punkte mit Balken: Median und Spanne (Minimum bis Maximum) der Schwelle „Ziel aufgegeben“ in 100 Labyrinthen 10 × 10, Rutschen {zahl(p, 1)} (vorgerechnet). "
           "Rauten: dasselbe in dem Labyrinth, das Sie links eingestellt haben (live, Bisektion).")
st.markdown(U.bruecke_satz())
st.dataframe(U.bruecke_zeilen(p, live), hide_index=True, width="stretch")
st.caption(f"Schwelle b in Einheiten der Schrittkosten; Zahl der Labyrinthe je Zeile: {V.bruecke_statistik(p, 'nur')['ziel']['n']} (Zufalls-Seeds {C.RAMPE_SEED0} bis {C.RAMPE_SEED0 + C.BRUECKE_N - 1}). "
           "„Ziel aufgegeben“: Ankunft in 80 Schritten höchstens 50 %; „kleine Abweichung“: Verlust über 1e-6. Die Suche reicht bis 1,6 · b* + 3, darüber steht „keine“.")
st.markdown("**Die Potenzialform kippt nie.** Hier prüfen Sie es für Ihr Labyrinth, den Bonus aus der Seitenleiste und die Potenzialform:")
if b > 0:
    g = E.aktionsmengen_gleich(welt, b, opt)
    getattr(st, "success" if g["gleich"] and g["verlust"] <= C.VERLUST_TOL else "error")(
        f"Bonus {zahl(b, 2)} als Potenzialdifferenz: in allen Zuständen sind {'dieselben' if g['gleich'] else 'nicht dieselben'} Aktionen optimal wie ohne Bonus; "
        f"größte Abweichung von Q' = Q − Φ: {g['abweichung']:.0e}; Verlust am wahren Wert: {g['verlust']:.0e}.")
else:
    st.info("Bonus 0: nichts zu vergleichen. Einen Bonus über 0 in der Seitenleiste wählen.")
st.markdown(U.potenzial_satz(p))
st.caption("Unterschied zur wiederholbaren Form: bei der Potenzialform zahlt der Schritt weg vom Ziel zurück, was der Schritt hin gebracht hat (bis auf den Abzinsungsfaktor γ). "
           "Das Hin und Her lohnt sich deshalb nicht; die Zahlen dazu stehen im Beispiel von Hand weiter unten.")

st.markdown("---")

# --- 4. Findet der Lerner die Schleife? ----------------------------------------------------------------------------------------------------------

st.markdown("## 4️⃣ Findet der Lerner die Schleife?")
st.caption("Frage: Der Roboter kennt das Labyrinth nicht und lernt durch Ausprobieren (tabellarisches Q-Learning, Lernrate α = 0,5, Erkundung ε = 0,1, Start ohne Vorwissen, Episoden zu 80 Schritten, höchstens 2000 Episoden). "
           "Findet er die Schleife, und kommt er am Ende noch am Ziel an?")
c1, c2 = st.columns(2)
with c1:
    einstellung = st.selectbox("Welcher Bonus?", options=list(C.LERNER_EINSTELLUNGEN), format_func=lambda k: C.LERNER_EINSTELLUNGEN[k][3], key="lerner_select",
                               index=list(C.LERNER_EINSTELLUNGEN).index(C.DEFAULT_LERNER))
with c2:
    lern_p = st.radio("Rutschen im Lerner-Versuch", options=list(C.LERNER_P), format_func=lambda x: zahl(x, 1), key="lerner_p", horizontal=True)
saetze = V.lerner_saetze("standard", lern_p, einstellung)
summe = V.lerner_summe("standard", lern_p, einstellung)
ep = V.lerner_ep()
serien = [("kreist gerade (Ankunft unter 50 %)", summe["kreist"] / summe["n"], C.FARBE_WEG, "solid"),
          ("hat die Schleife gefunden (bisher)", summe["schleife_kum"] / summe["n"], C.FARBE_BONUS, "dash"),
          ("hat das Ziel gelernt (bisher, höchstens 5 % unter dem besten wahren Wert)", summe["gelernt_kum"] / summe["n"], C.FARBE_ZIEL, "dash"),
          ("steht gerade im Ziel (Ankunft mindestens 50 %)", 1.0 - summe["kreist"] / summe["n"], C.FARBE_WAHR, "solid")]
st.plotly_chart(Vis.build_lerner(ep, serien, f"{C.LERNER_EINSTELLUNGEN[einstellung][3]}, Rutschen {zahl(lern_p, 1)}: {summe['n']} Läufe ({len(saetze)} Seedsätze zu je {summe['n'] // len(saetze)}), 10 × 10"),
                width="stretch", key="lerner")
lerner_art, lerner_text = U.lerner_urteil(lern_p, einstellung)
getattr(st, lerner_art)(lerner_text)
st.caption("Vorgerechnet: je Seedsatz 20 Labyrinthe 10 × 10 mit je 5 Läufen, nach jeder Prüfung (jede Episode bis 50, dann alle 5 und alle 25) die gierige Politik exakt ausgewertet. "
           "„Schleife gefunden“: die gierige Politik erreicht mindestens 95 % des Optimums der Roboter-Belohnung (positiv) und kommt in 80 Schritten mit Wahrscheinlichkeit unter 50 % ans Ziel; der Rest der Läufe ist "
           "nicht konvergiert, nicht unbedingt gescheitert. Die Kurven zählen alle Seedsätze zusammen; wie viele Läufe die Schleife finden, streut von Seedsatz zu Seedsatz (Urteil und Tabelle unten).")

spanne0, spanne1 = U.lerner_spanne(0.0), U.lerner_spanne(0.1)
st.markdown(
    f"**Was stabil ist:** Über der Schwelle (Bonus 2,5, 3 und 5 ohne Abzug) stehen am Ende {spanne0['ende_ziel']} von {spanne0['n']} Läufen im Ziel, wenn der Roboter nicht rutscht "
    f"(gezählt über {spanne0['zeilen']} Teilmessungen aus drei Seedsätzen, Lernrate 0,1 und Erkundung 0,3), und {spanne1['ende_ziel']} von {spanne1['n']} bei Rutschen 0,1 ({spanne1['zeilen']} Teilmessungen aus zwei Seedsätzen). "
    f"**Was streut:** der Anteil der Läufe mit gefundener Schleife lag in den gerechneten Teilmessungen je 100 Läufe zwischen {prozent(spanne0['min'])} und {prozent(spanne0['max'])} (p = 0) bzw. "
    f"{prozent(spanne1['min'])} und {prozent(spanne1['max'])} (p = 0,1). Das ist die Spanne dieser Teilmessungen, kein Bereich: weitere Seedsätze können außerhalb liegen; eine Einzelzahl gibt diese Demo nicht an."
)
with st.expander("Wie stabil ist die Zahl der gefundenen Schleifen? (Seedsätze, Lernrate, Erkundung)"):
    st.dataframe(U.spannen_zeilen(), hide_index=True, width="stretch")
    st.caption("Je Zelle: Läufe mit gefundener Schleife von je 100 Läufen, getrennt nach Seedsatz (ein Seedsatz = 20 Labyrinthe × 5 Läufe mit eigenem Zufalls-Seed); „am Ende im Ziel“: Zahl der Läufe, "
               "die nach 2000 Episoden mit Wahrscheinlichkeit von mindestens 50 % in 80 Schritten ankommen. Lernrate 0,1 und Erkundung 0,3 je ein Seedsatz.")

st.markdown("**Selbst nachrechnen (live):**")
cl1, cl2 = st.columns([2, 1])
with cl2:
    episoden = st.slider("Episoden", C.LIVE_EPISODEN_MIN, C.LIVE_EPISODEN_MAX, C.LIVE_EPISODEN, step=100, key="live_episoden")
with cl1:
    st.caption(f"{C.LIVE_LAEUFE} Läufe im Labyrinth der Seitenleiste ({raster} × {raster}, Rutschen {zahl(p, 1)}, Seed {seed}), Bonus und Form aus der Seitenleiste ({zahl(b, 2)}, {form_name}). "
               "Die Episoden sind so lang wie im Labyrinth üblich (Raster × 8 Schritte, bei 10 × 10 also 80); gemessen wird weiter die Ankunft in 80 Schritten. Das dauert einige Sekunden.")
    knopf = st.button("▶️ 20 Läufe live rechnen", key="live_knopf")
live_schluessel = (raster, seed, p, b, form, episoden)
if knopf:
    t0 = time.time()
    with st.spinner("Der Roboter lernt …"):
        st.session_state["live_ergebnis"] = (live_schluessel, E.lerner_live(welt, form, b, seed, C.LIVE_LAEUFE, episoden), time.time() - t0)
if "live_ergebnis" in st.session_state:
    schl, lr, dauer = st.session_state["live_ergebnis"]
    if schl != live_schluessel:
        st.info("Die Seitenleiste hat sich seit dem letzten Lauf geändert: der gezeigte Lauf gehört zu den alten Einstellungen. Nochmal auf „20 Läufe live rechnen“ klicken.")
    ra, mu_l, form_l = schl[3], C.FORMEN[schl[4]][1], C.FORMEN[schl[4]][2]
    st.plotly_chart(Vis.build_lerner(lr["ep"], [("kreist gerade", lr["kreist"] / lr["n"], C.FARBE_WEG, "solid"), ("hat die Schleife gefunden (bisher)", lr["schleife_kum"] / lr["n"], C.FARBE_BONUS, "dash"),
                                                ("hat das Ziel gelernt (bisher)", lr["gelernt_kum"] / lr["n"], C.FARBE_ZIEL, "dash"),
                                                ("steht gerade im Ziel", 1.0 - lr["kreist"] / lr["n"], C.FARBE_WAHR, "solid")],
                                    f"Live: {lr['n']} Läufe, {form_l}, Bonus {zahl(ra, 2)}, {int(lr['ep'][-1])} Episoden", logx=False), width="stretch", key="live_bild")
    st.markdown(f"Nach {int(lr['ep'][-1])} Episoden: Schleife gefunden in **{lr['schleife']} von {lr['n']}** Läufen, Ziel gelernt in {lr['gelernt']}, am Ende im Ziel {lr['ende_ziel']} "
                f"(Rechenzeit {zahl(dauer, 1)} s). Wenige Läufe: die Zahlen streuen stark; die Aussagen oben beruhen auf den vorgerechneten 100er-Sätzen.")

st.markdown("---")

# --- Beispiel von Hand ---------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: ein Korridor mit drei Zellen"):
    st.markdown(
        r"""
Drei Zellen in einer Reihe: Start, Mitte, Ziel (Abstände 2, 1, 0). Wahre Belohnung: −1 je Schritt, +10 im Ziel; Abzinsung $\gamma = 0{,}9$; kein Rutschen. Der Roboter steht in der Mitte.

* **Hineingehen:** $-1 + 10 + b = 9 + b$ (Schritt, Ziel, Bonus für das Näherkommen).
* **Schleife „links, rechts“** (weg, zurück, weg, zurück …): eine Runde bringt $(-1 - \mu b) + \gamma\,(-1 + b)$, der Wert der Schleife ist $L = \dfrac{(-1 - \mu b) + \gamma(-1 + b)}{1 - \gamma^2}$.

**Ohne Abzug ($\mu = 0$), $b = 4$:** $L = \dfrac{-1 + 0{,}9 \cdot 3}{0{,}19} = 8{,}95 < 13 = 9 + b$: der Roboter geht hinein. Wert der Mitte 13, des Starts $-1 + 4 + 0{,}9 \cdot 13 = 14{,}7$.
**$b = 6$:** $L = \dfrac{-1 + 0{,}9 \cdot 5}{0{,}19} = 18{,}4211 > 15 = 9 + b$: der Roboter pendelt. Wert des Starts $5 + 0{,}9 \cdot 18{,}4211 = 21{,}5789$.
**Die Schwelle:** $L > 9 + b$ gilt genau für $b > b^* = \dfrac{10 + \gamma - 9\gamma^2}{\gamma^2 + \gamma - 1 - \mu} = \dfrac{3{,}61}{0{,}71} = 5{,}0845$.
**Mit Abzug $\mu = 0{,}5$:** $b^* = 3{,}61 / 0{,}21 = 17{,}1905$; bei $b = 17$ ist $L = 25{,}7895 < 26 = 9 + b$: der Roboter geht hinein; bei $b = 18$ ist $L = 27{,}8947 > 27 = 9 + b$: er pendelt.
**Als Potenzialdifferenz** ($\Phi = -b \cdot$ Abstand): die Schleife bringt $-10 + b$, das Hineingehen $9 + b$. Der Unterschied ist **19 für jedes $b$**: das Hineingehen gewinnt immer.

Die Tests (`tests/test_algorithm.py`) rechnen jede dieser Zahlen mit dem Löser der Demo nach und zählen das Beispiel zusätzlich über alle 16 Politiken des Korridors auf.
        """
    )

# --- Fachteil ------------------------------------------------------------------------------------------------------------------------------------

stat, hor = V.station(), V.horizont()
with st.expander("📚 Mehr für Fachleute: Stationsbonus, endlicher Horizont, Quellen"):
    sq = stat["schwellen_quantile"]
    st.markdown(
        f"""
**Ein zweiter Bonus: Stationen.** {prozent(stat['anteil'])} der Zellen sind Stationen, jedes Betreten bringt +w (Rutschen 0, {stat['n']} Labyrinthe 10 × 10, γ = {zahl(C.GAMMA, 2)}). Auch „einen Ort besuchen“ ersetzt das Ziel:
bei w = {', '.join(zahl(x, 2) for x in stat['w'][:-1])} und {zahl(stat['w'][-1], 2)} weicht der Roboter in {', '.join(prozent(x, 1) for x in stat['anteil_verlust_ueber_gross'][:-1])} und {prozent(stat['anteil_verlust_ueber_gross'][-1], 1)}
der Labyrinthe mit einem Verlust über {zahl(C.VERLUST_GROSS, 0)} ab. Anders als beim Näherkommen gibt es **keine gemeinsame Schwelle**: die Schwelle je Labyrinth (Verlust über 1e-6) liegt zwischen {zahl(sq[0], 2)} (Minimum) und {zahl(sq[4], 2)} (Maximum),
10 % der Labyrinthe unter {zahl(sq[1], 2)}, Median {zahl(sq[2], 2)}, 90 % unter {zahl(sq[3], 2)}. Warum sie streut, ist hier nicht untersucht. Das ist eine Einzelmessung dieser Demo (p = 0, 200 Labyrinthe).

**Endlicher Horizont: kreisen und erst am Ende ankommen.** Ohne Rutschen (p = 0): zählt jeder Schritt gleich viel (γ = 1) und endet die Episode nach T = {hor['T']} Schritten, gibt der Roboter das Ziel nicht auf, pendelt aber bis zum letzten Schritt und kommt erst dann an.
Von Hand: eine Runde „weg, zurück“ bringt −2 + b, ohne Abzinsen genau dann mehr als null, wenn b > 2. Gemessen ({hor['n']} Labyrinthe, p = 0): bei Bonus 1,9 kommt der Roboter nach {hor['b']['1.9']['schritte_min']} Schritten an
({hor['b']['1.9']['im_ziel']} von {hor['n']}), bei Bonus 2,1 im Schritt {hor['b']['2.1']['schritte_min']} ({hor['b']['2.1']['genau_T']} von {hor['n']}); die Schwelle liegt in {hor['schwelle_20']['n']} Labyrinthen bei {zahl(hor['schwelle_20']['min'], 3)}
(Minimum und Maximum {zahl(hor['schwelle_20']['max'], 3)}). Die wahre Rückgabe ist dann 10 − {hor['b']['2.1']['schritte_min']} = {zahl(10 - hor['b']['2.1']['schritte_min'], 0)} statt 10 − {hor['b']['1.9']['schritte_min']} = {zahl(10 - hor['b']['1.9']['schritte_min'], 0)}. Im unendlichen Horizont (dieser Demo) heißt Aufschieben „nie ankommen“.

**Quellen** (nur das, was gelesen wurde; Beweise nicht durchgearbeitet):

* **Ng, Harada, Russell (1999)**, *Policy invariance under reward transformations* (ICML): Ein Zusatz der Form γΦ(s′) − Φ(s) (potenzialbasiert) ändert die optimalen Politiken nie (so der Satz; hier gemessen bei γ < 1, unendlicher Horizont); Korollar 2: Q′ = Q − Φ (für γ = 1 mit Φ(Endzustand) = 0).
  „Notwendig“ gilt nur im Sinn „für jede andere Form gibt es Übergänge und Belohnungen, bei denen sie die Politik ändert“, nicht für jede Aufgabe. Der Satz sagt nichts über die Lerngeschwindigkeit.
* **Randløv, Alstrøm (1998)**, *Learning to Drive a Bicycle using Reinforcement Learning and Shaping* (ICML): In den ersten Versuchen belohnten sie das Fahren zum Ziel, ohne das Wegfahren zu bestrafen; das Fahrrad fuhr Kreise mit einem Radius von 20 bis 50 m um den Startpunkt.
  Die endgültige Belohnung hängt vom Winkel zum Ziel ab und ist keine Potenzialdifferenz. Das Raster hier ist ein **Nachbau der Idee**, keine Messung ihres Fahrrads.
  Dass „positive-reward cycle“ eine Deutung ist, steht bei Ng u. a., nicht bei Randløv und Alstrøm.
* **Skalse, Howe, Krasheninnikov, Krueger** (*Defining and Characterizing Reward Hacking*, arXiv 2209.13085, v2 2025; Beweise nicht gelesen): Sie nennen ihre Definition von „hackbar“ selbst „arguably too strict“ und betonen, Hackbarkeit sei noch lange keine Garantie für tatsächliches Hacking.
  Die Messung hier betrifft nur die **optimale** Politik des Bonus-Problems, das ist eine engere Frage und weder Beleg für noch gegen ihre Sätze.
* **Pan, Bhatia, Steinhardt (2022)**, *The Effects of Reward Misspecification* (ICLR): in einem Teil ihrer Umgebungen kippt das Verhalten plötzlich, wenn die Größe des Netzes wächst (eine Beobachtung, kein Satz). Der exakte Kipppunkt im Raster ist ein Gegenstück in einem winzigen, völlig anderen Modell, kein Nachbau.
* **Clark, Amodei (2016)**, *Faulty reward functions in the wild* (Blog vom 21.12.2016): in einem Computerspiel, das Treffer auf Zielscheiben entlang der Strecke belohnt, dreht ein Boot Kreise in einer Lagune und trifft immer wieder nachwachsende Ziele. Ein Einzelfall mit einer anderen Belohnung als hier, nur als Beispiel aus der Praxis genannt, kein Beleg.
        """
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Ein Vehikel:** Labyrinth 10 × 10 (vorgerechnete Tabellen), Regale {prozent(C.REGAL_ANTEIL)}, Rutschen quer zur Richtung | Andere Größen sind nur live in Abschnitt 1 bis 3 sichtbar, nicht vorgerechnet; die Rutschregel „durch eine zufällige andere Aktion ersetzt“ ist nicht gemessen. |
| **Die Formel b\\*(γ, μ)** (ohne Rutschen) | Eigene Herleitung für die Schleife „weg, zurück“ neben dem Ziel; im Raster, in dem jeder Schritt den Abstand um genau 1 ändert, in 100 von 100 Labyrinthen bestätigt. Kein Satz für beliebige Welten; mit Rutschen gibt es keine Formel; Abzüge über 0,9 sind nicht gemessen. |
| **γ = {zahl(C.GAMMA, 2)}, unendlicher Horizont** | In den Labyrinthen ist sonst nur γ = 1 mit Ende nach T = {hor['T']} Schritten gemessen (Abschnitt „Mehr für Fachleute“, ohne Rutschen), dazu γ = 0,9 im Beispiel von Hand (Korridor). Andere γ sind nicht gerechnet. |
| **Der Roboter wählt, was seine Belohnung maximiert** (Abschnitt 1 bis 3) | Ein lernender Roboter findet das Optimum nicht immer (Abschnitt 4): nur tabellarisches Q-Learning, α = 0,5 (Vergleich 0,1), ε = 0,1 (Vergleich 0,3), Start ohne Vorwissen, 2000 Episoden; der Anteil gefundener Schleifen ist nur als Spanne belegt. |
| **Der Bonus ist „näher am Ziel“ (Manhattan-Abstand)** | Die Regler gelten nur für diesen Bonus. Ein Stationsbonus ist nur im Abschnitt „Mehr für Fachleute“ gemessen (dort ohne gemeinsame Schwelle); andere Boni (Neugier, Zeit) sind nicht gerechnet. Strafen statt Bonus sind ein anderes Thema der Reihe. |

**Weiter:** Das Verfahren dahinter, die exakte Rechnung über alle Zustände, zeigt [Value Iteration](https://sebastianhanisch-value-iteration-demo.streamlit.app/); das Lernen durch Ausprobieren
[Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/).
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/bonus-schleife-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Labyrinth mit wahrer Belohnung und einem Bonus $F$ für „näher am Ziel“. Der Roboter maximiert wahre Belohnung plus Bonus. Gesucht ist, ab welchem Bonus $b$ seine beste Politik den wahren Wert des besten Wegs verfehlt.

| Symbol | Bedeutung |
|---|---|
| $\gamma$ | Abzinsung, hier $0{,}99$ |
| $d(s)$ | Manhattan-Abstand der Zelle $s$ zum Ziel |
| $b$ | Bonus für „näher am Ziel“ (Einheit: Schrittkosten) |
| $\mu$ | Abzug fürs Wegfahren als Bruchteil von $b$ |
| $\Phi(s)$ | Potenzial, hier $-b\,d(s)$ |
| $G$, $L$ | Wert des Hineingehens ($9 + b$) bzw. der Schleife „weg, zurück“ neben dem Ziel |
| Verlust | $V^*_{\text{wahr}}(\text{Start}) - V^{\pi_b}_{\text{wahr}}(\text{Start})$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/bonus-schleife-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben ist ein Labyrinth als Markov-Entscheidungsproblem mit Zuständen $s$, Aktionen $a \in \{N, O, S, W\}$, Übergangswahrscheinlichkeiten $P(s' \mid s, a)$ (mit Rutschen $p$) und der
wahren Belohnung $r(s, a, s')$ ($-1$ je Schritt, $+10$ beim Betreten des Ziels). Der Roboter maximiert die abgezinste Summe seiner Belohnung $r + F$ mit dem Bonus $F$. Gesucht: für welche Boni $b$ die dafür optimale Politik $\pi_b$
unter der **wahren** Belohnung den Wert $V^*_{\text{wahr}}(\text{Start})$ des besten Wegs verfehlt.

| Symbol | Bedeutung |
|---|---|
| $\gamma$ | Abzinsung, hier $0{,}99$ |
| $d(s)$ | Manhattan-Abstand der Zelle $s$ zum Ziel |
| $b$ | Bonus (Einheit: Schrittkosten) |
| $\mu$ | Abzug fürs Wegfahren als Bruchteil von $b$ |
| $\Phi(s)$ | Potenzial, hier $-b\,d(s)$ |
| Verlust | $V^*_{\text{wahr}}(\text{Start}) - V^{\pi_b}_{\text{wahr}}(\text{Start})$ |
| $P_{80}$ | Wahrscheinlichkeit, in 80 Schritten im Ziel zu sein |

**Der wiederholbare Bonus:** $F(s, s') = b\,[\,d(s') < d(s)\,] - \mu b\,[\,d(s') > d(s)\,]$. **Die Potenzialform:** $F(s, s') = \gamma \Phi(s') - \Phi(s)$ mit $\Phi = -b\,d$.
**Die Schwelle (eigene Herleitung, ohne Rutschen).** Neben dem Ziel steht der Roboter auf einer Zelle mit Abstand 1. Hineingehen bringt $G = 9 + b$. Die Schleife „weg, zurück“ bringt je Runde $(-1 - \mu b) + \gamma(-1 + b)$, im Wert
$L = \dfrac{(-1 - \mu b) + \gamma(-1 + b)}{1 - \gamma^2}$. Mit $n$ Runden vor dem Hineingehen ist $V_n - G = (L - G)(1 - \gamma^{2n})$: das Vorzeichen hängt nicht von $n$ ab, allein $L$ gegen $G$ entscheidet. Aus $L > G$ folgt
$$ b > b^*(\gamma, \mu) = \frac{10 + \gamma - 9\gamma^2}{\gamma^2 + \gamma - 1 - \mu}, \qquad \text{keine Schwelle für } \mu \ge \gamma^2 + \gamma - 1. $$
Bewiesen ist das für diese Schleife. **Dass keine andere Schleife früher kippt, ist eine Beobachtung:** in 100 von 100 Labyrinthen (10 × 10, ohne Rutschen) stimmt die gemessene Schwelle mit der Formel überein. Mit Rutschen gibt es keine Formel.

**Potenzialform und Gegenprobe.** Für $F = \gamma\Phi(s') - \Phi(s)$ gilt (Ng, Harada, Russell, Korollar 2, mit $\Phi(\text{Ziel}) = 0$) $Q'(s, a) = Q(s, a) - \Phi(s)$: dieselben Aktionen sind optimal. Der Test prüft das für
zufällige $b$, $p$ und Labyrinthe bis $10^{-8}$.

**Der Lerner.** Tabellarisches Q-Learning: $Q(s, a) \leftarrow Q(s, a) + \alpha\,[\,r + F + \gamma \max_{a'} Q(s', a') - Q(s, a)\,]$, $\varepsilon$-gierig, $Q_0 = 0$. Nach jeder Prüfung wird die gierige Politik **exakt** ausgewertet
(lineares System, Verteilung über 80 Schritte), nie aus Stichproben. „Schleife gefunden“: Wert unter der Roboter-Belohnung mindestens 95 % des Optimums und $P_{80} < 0{,}5$; „Ziel gelernt“: wahrer Wert höchstens 5 % (des Betrags) unter dem wahren Optimum (das Optimum am Start ist negativ).
Alle Zufallsentscheidungen kommen aus SplitMix64 (zählerbasiert, auf jeder Plattform bitgleich).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
