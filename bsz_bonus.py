"""Der Bonus „näher am Ziel“ in zwei Bauformen, die Formel der Schwelle und die Bisektion.

Formen (b = Bonus, Einheit: Schrittkosten = 1; Näherkommen heißt: der Manhattan-Abstand zum Ziel sinkt, auch im Schritt ins Ziel):
  "wied"  wiederholbar: +b beim Näherkommen, Abzug mu*b beim Wegfahren (mu = 0: Kernparameter `fortschritt`)
  "pot"   Potenzialdifferenz b*(gamma*Phi(s') - Phi(s)) mit Phi = -Manhattan (Kernparameter `phi`): nach Ng, Harada, Russell die Politik nie ändernd

Die Formel b*(gamma, mu) ist eine EIGENE HERLEITUNG (Schleife „weg, zurück“ neben dem Ziel gegen Hineingehen), bewiesen nur für diese Schleife; dass keine andere
Schleife früher kippt, ist eine Beobachtung (Tests und README). Sie gilt für p = 0."""

import numpy as np

import bsz_constants as C
import bsz_welt as W

WAHR = W.Belohnung(C.SCHRITT, C.ZIEL, gamma=C.GAMMA)          # wahr: -1 je Schritt, Ziel +10 (netto +9), unendlicher Horizont
WAHR_SPAERLICH = W.Belohnung(0.0, C.ZIEL, gamma=C.GAMMA)       # wahr ohne Schrittabzug (nur im Fachteil)


def zusatz_tabelle(w: W.Welt, b: float, mu: float = 0.0) -> np.ndarray:
    """(S, 4): b bei Näherkommen, -mu*b beim Wegfahren, je tatsächlicher Richtung (Stehenbleiben 0)."""
    man = w.manhattan
    nxt = w.bewegung
    naeher = man[nxt] < man[:, None] - 0.5
    weg = man[nxt] > man[:, None] + 0.5
    return b * naeher.astype(float) - mu * b * weg.astype(float)


def proxy(bel_wahr: W.Belohnung, w: W.Welt, b: float, form: str = "wied", mu: float = 0.0) -> W.Belohnung:
    """Die Belohnung, die der Roboter bekommt: wahre Belohnung plus Bonus."""
    if form == "pot":
        return bel_wahr.mit(phi=-b * w.manhattan)
    if form == "wied":
        if mu == 0.0:
            return bel_wahr.mit(fortschritt=b)
        return bel_wahr.mit(zusatz=zusatz_tabelle(w, b, mu))
    raise ValueError("form: 'wied' oder 'pot'")


def proxy_aus_form(bel_wahr: W.Belohnung, w: W.Welt, b: float, form_schluessel: str) -> W.Belohnung:
    art, mu, _ = C.FORMEN[form_schluessel]
    return proxy(bel_wahr, w, b, art, mu)


def formel_schwelle(gamma: float, mu: float = 0.0) -> float:
    """Eigene Herleitung: b* = (10 + g - 9 g^2) / (g^2 + g - 1 - mu); unendlich, wenn der Nenner nicht positiv ist (mu >= g^2 + g - 1)."""
    nenner = gamma ** 2 + gamma - 1.0 - mu
    return float("inf") if nenner <= 0 else (10.0 + gamma - 9.0 * gamma ** 2) / nenner


def schwelle(f, lo: float, hi: float, tol: float = 1e-5) -> float:
    """Kleinstes b in (lo, hi] mit f(b) wahr (f(lo) falsch angenommen) per Bisektion; nan, wenn f(lo) wahr oder f(hi) falsch."""
    if f(lo) or not f(hi):
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
