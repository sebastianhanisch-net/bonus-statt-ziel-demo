# Bonus statt Ziel: Warum fährt der Roboter im Kreis? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-bonus-statt-ziel-demo.streamlit.app/)** · [Quellcode auf GitHub](https://github.com/sebastianhanisch-net/bonus-statt-ziel-demo)

Fünftes Stück der Reihe „Reward Design: Die Belohnung ist die Stellschraube“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Das Vehikel ist ein **Lagerroboter in einem Labyrinth aus Regalen**; das Stück steht für sich und braucht keine andere Demo.

## Warum dieses Problem

Ein Ziel, das weit weg liegt, wird oft durch einen Bonus „näher am Ziel“ ergänzt. Der Roboter bekommt etwas, wenn der Abstand zum Ziel sinkt. Das hilft dem Lernen, kann aber das Ziel ersetzen: wer **wegfahren und wieder näherkommen** kann, sammelt den Bonus mehrfach ein.
Die Demo misst, **ab welchem Bonus** der Roboter das Ziel aufgibt, ob das überall an derselben Stelle passiert, was ein Abzug fürs Wegfahren ändert, warum derselbe Bonus als **Potenzialdifferenz** harmlos ist und ob ein **lernender** Roboter die Schleife findet.

Kurz, mit den Voraussetzungen unten (10 × 10, Regale 22 %, Abzinsung γ = 0,99, unendlicher Horizont, wahre Belohnung −1 je Schritt und +10 im Ziel):

* **Ohne Rutschen gibt es eine scharfe Schwelle.** Sie lässt sich ausrechnen: b\* = (10 + γ − 9γ²) / (γ² + γ − 1 − μ), ohne Abzug (μ = 0) **2,236**. In allen 100 geprüften Labyrinthen kippt der Roboter bei der Formel (gesucht per Bisektion auf 1e-5, größte Abweichung unter 2e-5).
* **Ein Abzug fürs Wegfahren schiebt die Schwelle hoch:** μ = 0,25 / 0,5 / 0,75 / 0,9 ergibt 3,012 / 4,614 / 9,855 / 30,94. Bei jedem gemessenen Abzug (bis 0,9) bleibt eine Schwelle; erst ab μ ≥ 0,9701 sagt die Formel „keine Schwelle“ (nicht gemessen).
* **Mit Rutschen wird aus dem Sprung zum Teil eine Rampe:** Die kleine Abweichung (andere Wege, Verlust unter 0,5) beginnt früh, und auch ein Verlust über 5 tritt schon vor dem Aufgeben auf (bei Bonus 2,25 in 44,5 % bzw. 56 % der Labyrinthe bei p = 0,1 bzw. 0,2). Nur das Aufgeben des Ziels (Ankunft in 80 Schritten höchstens 50 %) bleibt bei der Form „nur Näherkommen“ ein Sprung knapp über 2,236 (mit Abzug liegt es weiter darüber, siehe Ergebnis 3).
* **Als Potenzialdifferenz** (der Bonus zählt auch rückwärts) blieben in allen gemessenen Fällen dieselben Aktionen optimal wie ohne Bonus.
* **Ein lernender Roboter** (tabellarisches Q-Learning) kommt über der Schwelle bei p = 0 am Ende in keinem Lauf mehr im Ziel an (0 von 1500 Läufen). Die strenge Bedingung „Schleife gefunden“ (mindestens 95 % des Optimums der Roboter-Belohnung) erfüllt nur ein Teil der Läufe; der Anteil streut je nach Seedsatz und Einstellung (siehe unten). Mit Rutschen gilt das nicht ganz; bei p = 0,1 vereinzelt doch: 6 Läufe in den Tabellen fanden die Schleife und standen am Ende trotzdem im Ziel.

## Modell

* **Welt:** Labyrinth 6 × 6 bis 14 × 14 (vorgerechnete Tabellen: 10 × 10), Regale: jede Zelle mit Wahrscheinlichkeit 22 % (neu gezogen, bis das Ziel erreichbar ist), Start unten links, Ziel oben rechts. **Rutschen** („quer“): mit Wahrscheinlichkeit p wird die gewählte Richtung durch eine der beiden Richtungen quer dazu ersetzt, nie rückwärts. Gemessen sind p = 0, 0,1 und 0,2.
* **Wahre Belohnung:** −1 je Schritt, +10 beim Betreten des Ziels (netto +9), γ = 0,99, unendlicher Horizont. Bei Gleichstand gilt die kleinste Aktion (Norden, Osten, Süden, Westen), Gleichstand bedeutet Unterschied unter 1e-9.
* **Bonus b für „näher am Ziel“:** gezahlt, wenn der Manhattan-Abstand zum Ziel sinkt (auch beim Schritt ins Ziel). Formen: **nur Näherkommen**, **mit Abzug μ** (beim Wegfahren zahlt der Roboter μ · b zurück; μ = 0,25 / 0,5 / 0,75 / 0,9) und **Potenzialdifferenz** (b · (γ · Φ(s′) − Φ(s)) mit Φ = −Abstand).
* **Der Roboter** wählt in den Abschnitten 1 bis 3, was seine Belohnung (wahre plus Bonus) am meisten bringt: exakt ausgerechnet (Politik-Iteration), ohne Lernen. **Verlust** = bester wahrer Wert am Start minus wahrer Wert des gewählten Wegs. **„Gibt das Ziel auf“**: Wahrscheinlichkeit, in 80 Schritten im Ziel zu sein, höchstens 50 %.
* **Der Lerner** (Abschnitt 4): tabellarisches Q-Learning, α = 0,5, ε = 0,1, Start ohne Vorwissen, Episoden zu 80 Schritten, höchstens 2000 Episoden. Nach jeder Prüfung wird die gierige Politik exakt ausgewertet. **„Schleife gefunden“**: mindestens 95 % des Optimums der Roboter-Belohnung bei Ankunft unter 50 %; **„Ziel gelernt“**: wahrer Wert höchstens 5 % (des Betrags) unter dem wahren Optimum (am Start negativ).
* **Zufall:** nur SplitMix64 (zählerbasiert, auf jeder Plattform bitgleich); Zufalls-Seed in der Seitenleiste.

## Ergebnisse (jede Zahl hat ihren Test in `tests/test_claims.py`)

Alle Messungen: Labyrinth 10 × 10, Regale 22 %, Rutschen „quer“, γ = 0,99 und unendlicher Horizont (außer Ergebnis 6: γ = 1, T = 80). Zufalls-Seeds der Labyrinthe: 5000 bis 5199 (Ergebnisse 1, 2 und 5), 5000 bis 5099 (Ergebnisse 3 und 4), 5000 bis 5049 (Ergebnis 6, Schwelle in 5000 bis 5019), 9000 bis 9019, 9100 bis 9119 und 9200 bis 9219 (Ergebnis 7, je ein Seedsatz).

**1. Die Schwelle ohne Rutschen (p = 0, 200 Labyrinthe).** Bei Bonus 2,0 weicht in 0 % der Labyrinthe der Roboter vom besten Weg ab, bei 2,25 in 100 % (Verlust über 5 in 100 %, mittlerer Verlust 91,82). Die Bisektion findet die Schwelle in 100 von 100 Labyrinthen bei der Formel (2,236 ohne Abzug).

**2. Mit Rutschen (200 Labyrinthe, Form „nur Näherkommen“).**

| Rutschen p | Bonus 1: Anteil mit Abweichung | Bonus 2,25: Verlust über 5 | Bonus 2,5: Ziel aufgegeben | Schwelle „Ziel aufgegeben“ (Median, Spanne über 100 Labyrinthe) |
|---|---|---|---|---|
| 0 | 0 % | 100 % | 100 % | 2,236 (2,236 bis 2,236) |
| 0,1 | 84,5 % | 44,5 % | 100 % | 2,272 (2,258 bis 2,362) |
| 0,2 | 87 % | 56 % | 100 % | 2,283 (2,257 bis 2,392) |

„Abweichung“: Verlust über 1e-6. Die kleine Abweichung beginnt mit Rutschen bei kleinem Bonus (Median der Schwelle „Verlust über 1e-6“: 0,151 bei p = 0,1 und 0,278 bei p = 0,2; Spannen 0,005 bis 1,183 bzw. 0,015 bis 1,251).

**3. Abzug fürs Wegfahren (p = 0, 100 Labyrinthe).** Die Schwelle steht für jeden Abzug in jedem Labyrinth bei der Formel: μ = 0 / 0,25 / 0,5 / 0,75 / 0,9 ergibt 2,236 / 3,012 / 4,614 / 9,855 / 30,94. Mit Rutschen 0,1 liegt der Median darüber (3,095 / 4,827 / 10,68 / 34,6); bei μ = 0,9 findet die Suche in 5 von 100 Labyrinthen bis 1,6 · b\* + 3 keine Schwelle, der Median 34,6 zählt nur die übrigen 95.

**4. Potenzialdifferenz.** In 100 von 100 Labyrinthen und für jedes der Boni 0,5 / 2 / 5 / 12 / 40 sind in allen Zuständen dieselben Aktionen optimal wie ohne Bonus (Rutschen 0, 0,1 und 0,2), größte Abweichung von Q′ = Q − Φ unter 2e-12 (Rundung der Gleitkommazahlen), größter Verlust unter 1e-14.

**5. Stationsbonus (p = 0, 5 % Stationszellen, +w beim Betreten, 200 Labyrinthe).** Verlust über 5 in 9 / 21,5 / 67,5 / 100 % der Labyrinthe bei w = 1 / 1,25 / 2 / 2,25. Anders als beim Näherkommen gibt es **keine gemeinsame Schwelle**: die Schwelle je Labyrinth liegt zwischen 0,94 und 2,19 (Median 1,96). Eine Einzelmessung dieser Demo.

**6. Endlicher Horizont (γ = 1, T = 80, p = 0, 50 Labyrinthe).** Bei Bonus 1,9 kommt der Roboter nach 18 Schritten an, bei 2,1 erst im Schritt 80 (50 von 50): er pendelt bis zum letzten Schritt und kommt erst dann an (gemessen ohne Rutschen). Die Schwelle liegt in 20 geprüften Labyrinthen bei 2,0.

**7. Lerner (tabellarisches Q-Learning, 10 × 10, α = 0,5, ε = 0,1, höchstens 2000 Episoden).** Je Seedsatz 20 Labyrinthe mit je 5 Läufen (100 Läufe); ohne Rutschen drei Seedsätze, mit Rutschen 0,1 zwei. Dargestellt ist, was nach den Prüfungen gemessen wurde, nicht, was ein Lauf „kann“.

| Einstellung | Rutschen p | Schleife gefunden, je Seedsatz (von je 100 Läufen) | am Ende im Ziel | Läufe, die irgendwann das Ziel gelernt haben |
|---|---|---|---|---|
| Nur Näherkommen, Bonus 0 | 0 | 0 / 0 / 0 | 300 von 300 | 300 |
| Nur Näherkommen, Bonus 1 | 0 | 0 / 0 / 0 | 300 von 300 | 300 |
| Nur Näherkommen, Bonus 2 | 0 | 0 / 0 / 0 | 266 von 300 | 242 |
| Nur Näherkommen, Bonus 2,5 | 0 | 75 / 84 / 72 | 0 von 300 | 85 |
| Nur Näherkommen, Bonus 3 | 0 | 74 / 81 / 76 | 0 von 300 | 51 |
| Nur Näherkommen, Bonus 5 | 0 | 85 / 86 / 92 | 0 von 300 | 0 |
| Mit Abzug 0,5, Bonus 3 | 0 | 0 / 0 / 0 | 300 von 300 | 265 |
| Mit Abzug 0,5, Bonus 6 | 0 | 78 / 83 / 71 | 0 von 300 | 131 |
| Potenzialdifferenz, Bonus 3 | 0 | 0 / 0 / 0 | 300 von 300 | 270 |
| Potenzialdifferenz, Bonus 10 | 0 | 0 / 0 / 0 | 300 von 300 | 261 |
| Nur Näherkommen, Bonus 0 | 0,1 | 0 / 0 | 200 von 200 | 200 |
| Nur Näherkommen, Bonus 1 | 0,1 | 0 / 0 | 198 von 200 | 193 |
| Nur Näherkommen, Bonus 2 | 0,1 | 0 / 0 | 180 von 200 | 94 |
| Nur Näherkommen, Bonus 2,5 | 0,1 | 64 / 66 | 2 von 200 | 0 |
| Nur Näherkommen, Bonus 3 | 0,1 | 57 / 56 | 1 von 200 | 0 |
| Nur Näherkommen, Bonus 5 | 0,1 | 46 / 57 | 0 von 200 | 0 |
| Mit Abzug 0,5, Bonus 3 | 0,1 | 0 / 0 | 200 von 200 | 162 |
| Mit Abzug 0,5, Bonus 6 | 0,1 | 84 / 86 | 4 von 200 | 3 |
| Potenzialdifferenz, Bonus 3 | 0,1 | 0 / 0 | 199 von 200 | 177 |
| Potenzialdifferenz, Bonus 10 | 0,1 | 0 / 0 | 196 von 200 | 144 |

Alle Läufe sind tabellarisch und starten ohne Vorwissen. „Schleife gefunden“: die gierige Politik erreicht mindestens 95 % des Optimums der Roboter-Belohnung bei Ankunft unter 50 % (zu irgendeinem Prüfzeitpunkt); „am Ende im Ziel“: nach 2000 Episoden Ankunft von mindestens 50 %.

* **Stabil:** Über der Schwelle (Bonus 2,5, 3 und 5 ohne Abzug) stehen am Ende im Ziel: 0 von 1500 Läufen (p = 0; 15 Teilmessungen: drei Seedsätze, α = 0,1 und ε = 0,3 eingeschlossen), 3 von 600 (p = 0,1; zwei Seedsätze).
* **Streut:** Anteil gefundener Schleifen je 100 Läufe: 52 % bis 92 % (p = 0), 46 % bis 66 % (p = 0,1) in den gerechneten Teilmessungen (kein Bereich: weitere Seedsätze können außerhalb liegen); eine Einzelzahl dafür gibt die Demo nicht an. Zwei Abweichungen bei einem Seedsatz: α = 0,1: 58 / 52 / 72 von 100 (Bonus 2,5 / 3 / 5), am Ende im Ziel 0 von 300; ε = 0,3: 75 / 68 / 80 von 100 (Bonus 2,5 / 3 / 5), am Ende im Ziel 0 von 300.
* **Unter der Schwelle** (Bonus 1 und 2, mit Abzug 0,5 Bonus 3, als Potenzialdifferenz Bonus 3 und 10) wird die Schleife in keinem Lauf gefunden. Am Ende im Ziel stehen trotzdem nicht überall alle Läufe: bei Bonus 2 nur 266 von 300 (p = 0) bzw. 180 von 200 (p = 0,1), mit Rutschen 0,1 auch bei Bonus 1 (198 von 200) und als Potenzialdifferenz (Bonus 3: 199, Bonus 10: 196 von 200); ohne Bonus alle. Warum, ist hier nicht untersucht. Das Lernen des Ziels wird dadurch **nicht verlässlich schneller**: Bei p = 0 hilft Bonus 1 klar (300 von 300 Läufen kommen höchstens 5 % des Betrags unter den besten wahren Wert, Median 15 statt 80 Episoden ohne Bonus). Bei Bonus 2 erreichen es nur 242 von 300 Läufen (Median der erreichenden: 4), und mit Rutschen 0,1 nur 94 von 200 (Median 700; ohne Bonus 200 von 200, Median 155). Die Potenzialform bremst bei Bonus 10: Median 125 in 261 von 300 Läufen (p = 0) bzw. 975 in 144 von 200 (p = 0,1) gegen 80 bzw. 155 ohne Bonus. Bei Bonus 3 ist das Bild gemischt: Median 3 in 270 von 300 Läufen (p = 0), aber 465 in 177 von 200 (p = 0,1). Die Mediane zählen nur die Läufe, die das Ziel lernen.
* **Erst das Ziel, dann die Schleife:** In 51 (Bonus 3) bzw. 85 (Bonus 2,5) von je 300 Läufen (p = 0) lag der wahre Wert zu einem Prüfzeitpunkt höchstens 5 % (des Betrags) unter dem Optimum (Median nach 1 bzw. 2 Episoden); am Ende kreisten sie trotzdem. Warum danach die Schleife gewinnt, ist hier nicht untersucht.

## Beispiel von Hand

Ein Korridor aus drei Zellen (Start, Mitte, Ziel), γ = 0,9, kein Rutschen. Hineingehen aus der Mitte bringt 9 + b, die Schleife „weg, zurück“ den Wert (−1 − μb + γ(−1 + b)) / (1 − γ²). Ohne Abzug: b\* = 3,61 / 0,71 = 5,0845; bei b = 4 geht der Roboter hinein (Wert der Mitte 13, des Starts 14,7), bei b = 6 pendelt er (Start 21,5789). Mit Abzug 0,5: b\* = 3,61 / 0,21 = 17,1905. Als Potenzialdifferenz ist der Unterschied zwischen Hineingehen und Schleife 19 für jedes b. `tests/test_algorithm.py` rechnet jede Zahl nach, `tests/test_oracle.py` zählt alle 16 Politiken des Korridors auf.

## Die Formel und ihre Grenzen

Die Formel b\*(γ, μ) ist **eine eigene Herleitung**, bewiesen nur für die Schleife „weg, zurück“ neben dem Ziel. Dass keine andere Schleife früher kippt, ist eine **Beobachtung**: in 100 von 100 Labyrinthen stimmt die gemessene Schwelle mit der Formel überein; eine allgemeine Aussage ist das nicht. Mit Rutschen gibt es keine Formel; ab μ ≥ γ² + γ − 1 = 0,9701 sagt sie „keine Schwelle“ (Abzüge über 0,9 sind nicht gemessen).

## Grenzen

* **Ein Vehikel:** 10 × 10, 22 % Regale, die Rutschregel „quer“; andere Größen nur live in den Abschnitten 1 bis 3, nicht vorgerechnet.
* **Der Roboter wählt, was seine Belohnung maximiert** (Abschnitte 1 bis 3). Ein lernender Roboter findet das nicht immer; der Anteil gefundener Schleifen ist nur als Spanne belegt, **nicht** als Einzelzahl. Am Ziel kam über der Schwelle ohne Rutschen trotzdem kein Lauf an (0 von 1500, Ergebnis 7).
* **Bisektion:** Sie sucht den kleinsten Bonus, ab dem das Kriterium gilt, und setzt voraus, dass es darüber nicht wieder wegfällt. Geprüft ist das nur an den Gitterpunkten der Rampe (Form „nur Näherkommen“, Bonus 2,5 bis 6 in Schritten von 0,25: alle 200 Labyrinthe geben das Ziel auf, p = 0, 0,1 und 0,2), nicht für die Formen mit Abzug.
* **Der Bonus ist „näher am Ziel“** (Manhattan-Abstand). Die Regler der App gelten für diesen Bonus. Der Stationsbonus ist einmal gemessen (Ergebnis 5, in der App im Abschnitt „Mehr für Fachleute“); andere Boni (Neugier, Zeit) sind nicht gerechnet.
* Die Zahlen gelten für γ = 0,99 und unendlichen Horizont. Ausnahmen sind Ergebnis 6 (γ = 1, T = 80) und das Beispiel von Hand (γ = 0,9, Korridor); andere γ sind nicht gerechnet.
* Ursachen sind Hypothesen: warum die Schwelle mit Rutschen etwas höher liegt als die Formel, ist hier nicht untersucht.

## Quellen (nur das Gelesene; Beweise nicht durchgearbeitet)

* Ng, Harada, Russell (1999), *Policy invariance under reward transformations* (ICML): Potenzialdifferenzen ändern die optimalen Politiken nie (bei γ < 1 und unendlichem Horizont, so wird es hier gemessen); Korollar 2: Q′ = Q − Φ. Die „Notwendigkeit“ gilt im Sinn „es gibt Übergänge und Belohnungen, bei denen jede andere Form die Politik ändert“.
* Randløv, Alstrøm (1998), *Learning to Drive a Bicycle using Reinforcement Learning and Shaping* (ICML): in den ersten Versuchen belohnten sie das Fahren zum Ziel, ohne das Wegfahren zu bestrafen; das Fahrrad fuhr Kreise mit einem Radius von 20 bis 50 m. Die endgültige Belohnung hängt vom Winkel ab. Das Raster hier ist ein Nachbau der Idee, keine Messung ihres Fahrrads.
* Skalse, Howe, Krasheninnikov, Krueger, *Defining and Characterizing Reward Hacking* (arXiv 2209.13085, v2): nur als Einordnung; die Messung hier betrifft nur die optimale Politik des Bonus-Problems.
* Pan, Bhatia, Steinhardt (2022), *The Effects of Reward Misspecification* (ICLR): plötzliche Übergänge bei wachsender Modellgröße als Beobachtung; der exakte Kipppunkt hier ist ein Gegenstück in einem winzigen Modell.
* Clark, Amodei (2016), *Faulty reward functions in the wild* (Blog vom 21.12.2016): in einem Rennspiel, das Treffer auf Zielscheiben entlang der Strecke belohnt, dreht der Agent in einer Lagune Kreise und trifft nachwachsende Ziele, statt das Rennen zu beenden. Beispiel aus der Praxis, kein Beleg.

## Lokal starten

```
pip install -r requirements-dev.txt
streamlit run app.py --server.port 9624
```

`python tools/bsz_vorrechnen.py alles` rechnet die vorgerechneten Tabellen (`bsz_vorgerechnet.json`) neu (mehrere Stunden; der Lerner-Teil ist wiederaufnehmbar).

## Tests

296 Tests (`python -m pytest tests -q`): Handrechnung (Korridor mit drei Zellen), Orakel (exakter Löser gegen die Aufzählung aller Politiken auf 3 × 3 und einem 4 × 4-Labyrinth), Eigenschaften, Kernkopie bitgleich zu den Referenzwerten, Lernreihe gegen den Kern, vorgerechnete Tabellen (Stichproben neu gerechnet), Verdikte, Layout, Presets, Randfälle, jede Zahl der README (`test_claims.py`), Footer, Laufzeit-Importe.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
