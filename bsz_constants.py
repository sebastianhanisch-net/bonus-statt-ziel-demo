"""Konstanten der Demo „Bonus statt Ziel“ (Präfix bsz_): Regler-Grenzen, feste Annahmen, Formen des Bonus, Presets, Farben.

Die Standardwerte der Welt und der Belohnung werden in tests/test_algorithm.py gegen die Standardwerte des Kerns (bsz_welt, bsz_lerner) geprüft."""

# ---------- feste Annahmen (wahre Belohnung, Horizont, Messung) ----------
GAMMA = 0.99                  # Abzinsung, unendlicher Horizont
SCHRITT = -1.0                # wahre Belohnung je Schritt
ZIEL = 10.0                   # Zusatz beim Betreten des Ziels (netto +9 mit dem Schrittabzug)
T_ANKUNFT = 80                # „in 80 Schritten im Ziel“ (Pz80); Episodenlänge des Lerners
REGAL_ANTEIL = 0.22
RUTSCHEN_ART = "quer"
KREIS_SCHWELLE = 0.5          # Pz80 höchstens 0,5: der Roboter „gibt das Ziel auf“
VERLUST_TOL = 1e-6            # Verlust darüber: „weicht ab“
VERLUST_KLEIN = 0.5
VERLUST_GROSS = 5.0
GUETE_ANTEIL = 0.95           # „95 % des Optimums“ (Lerner)

# ---------- Regler ----------
RASTER_MIN, RASTER_MAX, DEFAULT_RASTER = 6, 14, 10
P_WERTE = (0.0, 0.1, 0.2)     # gemessene Rutschwahrscheinlichkeiten (Regel „quer“)
DEFAULT_P = 0.0
B_MIN, B_MAX, B_SCHRITT, DEFAULT_B = 0.0, 6.0, 0.25, 3.0
SEED_MAX = 99999
DEFAULT_SEED = 5000

# Formen des Bonus: Schlüssel -> (Art, Abzug μ, Name)
FORMEN = {
    "nur": ("wied", 0.0, "Nur Näherkommen (kein Abzug fürs Wegfahren)"),
    "abzug25": ("wied", 0.25, "Mit Abzug 0,25 · Bonus fürs Wegfahren"),
    "abzug50": ("wied", 0.5, "Mit Abzug 0,5 · Bonus fürs Wegfahren"),
    "abzug75": ("wied", 0.75, "Mit Abzug 0,75 · Bonus fürs Wegfahren"),
    "abzug90": ("wied", 0.9, "Mit Abzug 0,9 · Bonus fürs Wegfahren"),
    "pot": ("pot", 0.0, "Als Potenzialdifferenz (der Bonus zählt auch rückwärts)"),
}
FORM_SCHLUESSEL = tuple(FORMEN)
DEFAULT_FORM = "nur"
MUS = (0.0, 0.25, 0.5, 0.75, 0.9)    # Abzug in der Brücke

# ---------- vorgerechnete Tabellen ----------
RAMPE_SEED0, RAMPE_N = 5000, 200       # Labyrinth-Seeds 5000 … 5199 (10 × 10)
BRUECKE_N = 100                         # Labyrinth-Seeds 5000 … 5099
RAMPE_B = tuple(round(0.25 * i, 2) for i in range(25))     # 0 … 6 in Schritten 0,25
STATION_W = (1.0, 1.25, 2.0, 2.25)
STATION_ANTEIL = 0.05
BRUECKE_B = (0.5, 2.0, 5.0, 12.0, 40.0)
LERNER_RASTER = 10
LERNER_LABYRINTHE = 20                  # je Seedsatz 20 Labyrinthe × 5 Läufe = 100 Läufe
LERNER_LAEUFE_JE = 5
LERNER_SEED_BASIS = {1: 9000, 2: 9100, 3: 9200}
LERNER_MAX_EPISODEN = 2000
ALPHA, EPS, Q0 = 0.5, 0.1, 0.0         # Standard des Lerners
LERNER_B = (0.0, 1.0, 2.0, 2.5, 3.0, 5.0)
# Einstellungen der Lernerreihe: Schlüssel -> (Form, Abzug μ, b, Name)
LERNER_EINSTELLUNGEN = {
    **{f"nur_{b:g}": ("wied", 0.0, b, f"Nur Näherkommen, Bonus {b:g}".replace(".", ",")) for b in LERNER_B},
    "abzug50_3": ("wied", 0.5, 3.0, "Mit Abzug 0,5, Bonus 3"),
    "abzug50_6": ("wied", 0.5, 6.0, "Mit Abzug 0,5, Bonus 6"),
    "pot_3": ("pot", 0.0, 3.0, "Potenzialdifferenz, Bonus 3"),
    "pot_10": ("pot", 0.0, 10.0, "Potenzialdifferenz, Bonus 10"),
}
DEFAULT_LERNER = "nur_3"
LERNER_P = (0.0, 0.1)
# (α, ε) -> Seedsätze je Einstellung; Standard und zwei Abweichungen (je ein Seedsatz mit den sechs Boni „nur Näherkommen“)
LERNER_VARIANTEN = {"standard": (0.5, 0.1), "alpha01": (0.1, 0.1), "eps03": (0.5, 0.3)}
LIVE_LAEUFE = 20
LIVE_EPISODEN = 500
LIVE_EPISODEN_MIN, LIVE_EPISODEN_MAX = 100, 500

# ---------- Presets ----------
PRESETS = {
    "Ohne Bonus": dict(raster=10, p=0.0, seed=DEFAULT_SEED, b=0.0, form="nur"),
    "Bonus 1: hilft": dict(raster=10, p=0.0, seed=DEFAULT_SEED, b=1.0, form="nur"),
    "Bonus 3: kreist": dict(raster=10, p=0.0, seed=DEFAULT_SEED, b=3.0, form="nur"),
    "Mit Abzug 0,5: Bonus 3 noch sicher": dict(raster=10, p=0.0, seed=DEFAULT_SEED, b=3.0, form="abzug50"),
    "Als Potenzialdifferenz: Bonus 6 harmlos": dict(raster=10, p=0.0, seed=DEFAULT_SEED, b=6.0, form="pot"),
    "Mit Rutschen 0,1: Bonus 2,5": dict(raster=10, p=0.1, seed=DEFAULT_SEED, b=2.5, form="nur"),
}
PRESET_HELP = {
    "Ohne Bonus": "Nur die wahre Belohnung: jeder Schritt kostet 1, das Ziel bringt 10. Der Roboter fährt auf kürzestem Weg zum Ziel.",
    "Bonus 1: hilft": "Bonus 1 für jeden Schritt, der näher ans Ziel führt: liegt unter der Schwelle, der Roboter fährt weiter zum Ziel.",
    "Bonus 3: kreist": "Bonus 3 liegt über der Schwelle 2,236: ohne Rutschen fährt der Roboter vor dem Ziel hin und her.",
    "Mit Abzug 0,5: Bonus 3 noch sicher": "Wer wegfährt, zahlt den halben Bonus zurück. Die Schwelle steigt von 2,236 auf 4,614: Bonus 3 ist noch sicher.",
    "Als Potenzialdifferenz: Bonus 6 harmlos": "Derselbe Bonus, aber er zählt auch rückwärts (Potenzialdifferenz): der Roboter fährt zum Ziel, auch bei Bonus 6.",
    "Mit Rutschen 0,1: Bonus 2,5": "Mit Rutschen 0,1 gibt es keine ausrechenbare Schwelle; Bonus 2,5 liegt knapp über 2,236.",
}

# ---------- Farben ----------
FARBE_WEG = "#d62728"
FARBE_BONUS = "#ff7f0e"
FARBE_WAHR = "#1f77b4"
FARBE_ZIEL = "#2ca02c"
FARBE_REGAL = "#4d4d4d"
FARBE_FREI = "#f2f2f2"
FARBEN_SERIEN = ("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b")
