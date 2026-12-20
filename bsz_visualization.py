"""Plotly-Figuren der Demo (alle Achsen fest, `fixedrange`, damit Touch-Scrollen nicht am Bild hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import bsz_constants as C

LAYOUT = dict(margin=dict(l=50, r=20, t=40, b=45), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), font=dict(size=13))


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _kommazahl(x, stellen=1):
    return f"{x:.{stellen}f}".replace(".", ",")


def build_labyrinth(w, besuche, weg=None, titel=""):
    """Das Labyrinth: Regale grau, Zellen nach der Zahl der Besuche in 80 Schritten gefärbt, bei p = 0 der Weg als Linie, Start „S“ und Ziel „Z“."""
    R, Cc = w.wand.shape
    regal = np.where(w.wand, 1.0, np.nan)
    unerreichbar = np.full((R, Cc), np.nan)
    z = np.full((R, Cc), np.nan)
    erreichbar = set(w.zellen)
    for r in range(R):
        for c in range(Cc):
            if not w.wand[r, c] and (r, c) not in erreichbar:
                unerreichbar[r, c] = 1.0
    for s, (r, c) in enumerate(w.zellen):
        z[r, c] = besuche[s]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=regal, colorscale=[[0, C.FARBE_REGAL], [1, C.FARBE_REGAL]], showscale=False, hoverinfo="skip", xgap=1, ygap=1))
    fig.add_trace(go.Heatmap(z=unerreichbar, colorscale=[[0, "#bbbbbb"], [1, "#bbbbbb"]], showscale=False, hoverinfo="skip", xgap=1, ygap=1))
    zmax = float(max(1.0, np.nanmax(z)))
    fig.add_trace(go.Heatmap(z=z, zmin=0, zmax=zmax, colorscale=[[0, "#f7f7f7"], [0.05, "#ffe9c7"], [1, "#d94801"]], xgap=1, ygap=1,
                             colorbar=dict(title=dict(text=f"Besuche in {C.T_ANKUNFT} Schritten", side="right"), thickness=12),
                             hovertemplate="Zeile %{y}, Spalte %{x}: %{z:.1f} Besuche<extra></extra>"))
    if weg is not None and len(weg) > 1:
        ys = [w.zellen[s][0] for s in weg]
        xs = [w.zellen[s][1] for s in weg]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", line=dict(color=C.FARBE_WEG, width=3), marker=dict(size=5), name="Weg", hoverinfo="skip", showlegend=False))
    sr, sc = w.zellen[w.start]
    zr, zc = w.zellen[w.ziel]
    for (r, c), text, farbe in (((sr, sc), "S", C.FARBE_WAHR), ((zr, zc), "Z", C.FARBE_ZIEL)):
        fig.add_annotation(x=c, y=r, text=f"<b>{text}</b>", showarrow=False, font=dict(color="white", size=14), bgcolor=farbe, borderpad=2)
    fig.update_layout(**LAYOUT, height=430, title=dict(text=titel, font=dict(size=14)))
    fig.update_xaxes(visible=False, range=[-0.5, Cc - 0.5])
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", scaleratio=1)
    return _fest(fig)


def _senkrechte(fig, x, text, farbe, dash, row=None, col=None, position="top right"):
    kw = dict(row=row, col=col) if row else {}
    fig.add_vline(x=x, line=dict(color=farbe, dash=dash, width=1.5), annotation_text=text, annotation_position=position, annotation_font=dict(size=11, color=farbe), **kw)


def build_kurve(bs, ver, pz, b_aktuell, b_formel=None, p=0.0):
    """Zwei Bilder über dem Bonus b für dieses Labyrinth: Wahrscheinlichkeit, in 80 Schritten am Ziel zu sein, und Verlust am wahren Wert."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=(f"Wahrscheinlichkeit, in {C.T_ANKUNFT} Schritten am Ziel zu sein", "Verlust am wahren Wert (Optimum minus Wert des Roboters)"))
    fig.add_trace(go.Scatter(x=bs, y=100 * np.asarray(pz), mode="lines+markers", line=dict(color=C.FARBE_ZIEL), name="am Ziel (%)", hovertemplate="b = %{x}: %{y:.0f} %<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=bs, y=ver, mode="lines+markers", line=dict(color=C.FARBE_WEG), name="Verlust", hovertemplate="b = %{x}: Verlust %{y:.1f}<extra></extra>"), row=2, col=1)
    for row in (1, 2):
        fig.add_vline(x=b_aktuell, line=dict(color="#555555", dash="dash", width=1.5), row=row, col=1)
    if b_formel is not None and np.isfinite(b_formel) and bs[0] <= b_formel <= bs[-1]:
        _senkrechte(fig, b_formel, f"b* = {_kommazahl(b_formel, 3)}" + (" (Formel)" if p == 0.0 else " (Formel gilt nur ohne Rutschen)"), C.FARBE_BONUS, "dot", row=1, col=1)
    fig.update_yaxes(range=[-5, 105], title_text="Prozent", row=1, col=1)
    fig.update_yaxes(title_text="Verlust", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text="Bonus b (gestrichelt: Ihre Einstellung)", row=2, col=1)
    fig.update_layout(**{**LAYOUT, "legend": dict(orientation="h", y=-0.2)}, height=470, showlegend=False)
    return _fest(fig)


def build_rampe(r, p, b_formel=None):
    """Vorgerechnet über viele Labyrinthe: Anteil, die abweichen (kleiner und großer Verlust) und das Ziel aufgeben."""
    fig = go.Figure()
    serien = (("Verlust über 1e-6: weicht ab", r["ueber_tol"], "#9ecae1", "dot"), ("Verlust über 0,5", r["ueber_klein"], C.FARBE_WAHR, "solid"),
              ("Verlust über 5", r["ueber_gross"], "#6a3d9a", "solid"), ("gibt das Ziel auf (Ankunft höchstens 50 %)", r["aufgegeben"], C.FARBE_WEG, "solid"))
    for name, y, farbe, dash in serien:
        fig.add_trace(go.Scatter(x=r["b"], y=100 * y, mode="lines+markers", name=name, line=dict(color=farbe, dash=dash), marker=dict(size=5),
                                 hovertemplate="b = %{x}: %{y:.1f} % der Labyrinthe<extra></extra>"))
    if b_formel is not None:
        _senkrechte(fig, b_formel, f"b* = {_kommazahl(b_formel, 3)} (p = 0)", C.FARBE_BONUS, "dot")
    fig.update_layout(**LAYOUT, height=380, title=dict(text=f"Anteil der {r['n']} Labyrinthe (10 × 10, Rutschen {_kommazahl(p, 1)})", font=dict(size=14)))
    fig.update_xaxes(title_text="Bonus b")
    fig.update_yaxes(title_text="Anteil der Labyrinthe (%)", range=[-3, 103])
    return _fest(fig)


def build_bruecke(formel_mu, formel_b, punkte, live, p, mu_grenze):
    """Schwelle b* über dem Abzug μ: Formel (Linie), gemessene Mediane über 100 Labyrinthe (Punkte mit Spanne Minimum bis Maximum), dieses Labyrinth (Rauten)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=formel_mu, y=formel_b, mode="lines", line=dict(color=C.FARBE_BONUS, dash="dot"), name="Formel b*(γ, μ), p = 0"))
    if punkte:
        mus = [q["mu"] for q in punkte]
        med = [q["median"] for q in punkte]
        fig.add_trace(go.Scatter(x=mus, y=med, mode="markers", name=f"gemessen: Median über 100 Labyrinthe (p = {_kommazahl(p, 1)})", marker=dict(color=C.FARBE_WAHR, size=9),
                                 error_y=dict(type="data", symmetric=False, array=[q["max"] - q["median"] for q in punkte], arrayminus=[q["median"] - q["min"] for q in punkte], thickness=1.5, width=4)))
    if live:
        fig.add_trace(go.Scatter(x=[q["mu"] for q in live], y=[q["b"] for q in live], mode="markers", name="dieses Labyrinth (Bisektion)",
                                 marker=dict(color=C.FARBE_WEG, size=11, symbol="diamond-open", line=dict(width=2))))
    fig.add_vline(x=mu_grenze, line=dict(color="#888888", dash="dash", width=1), annotation_text="ab hier gibt es keine Schwelle", annotation_position="top left", annotation_font=dict(size=11))
    fig.add_annotation(x=0.985, y=1.2, xref="x", yref="y", text="Potenzialform:<br>keine Schwelle", showarrow=False, font=dict(color=C.FARBE_ZIEL, size=12), align="center")
    fig.update_layout(**LAYOUT, height=400)
    fig.update_xaxes(title_text="Abzug μ fürs Wegfahren (Bruchteil des Bonus)", range=[-0.02, 1.03])
    fig.update_yaxes(title_text="Schwelle b*", range=[0, 56])
    return _fest(fig)


def build_lerner(ep, serien, titel="", logx=True):
    """Verläufe über die Episoden. `serien`: Liste (Name, Anteile 0..1, Farbe, Linienart)."""
    ep = np.asarray(ep)
    maske = ep >= 1 if logx else np.ones(len(ep), dtype=bool)
    fig = go.Figure()
    for name, y, farbe, dash in serien:
        fig.add_trace(go.Scatter(x=ep[maske], y=100 * np.asarray(y)[maske], mode="lines", name=name, line=dict(color=farbe, dash=dash, width=2.5),
                                 hovertemplate="Episode %{x}: %{y:.0f} %<extra></extra>"))
    fig.update_layout(**LAYOUT, height=380, title=dict(text=titel, font=dict(size=14)))
    fig.update_xaxes(title_text="Episoden" + (" (logarithmische Achse)" if logx else ""), type="log" if logx else "linear")
    fig.update_yaxes(title_text="Anteil der Läufe (%)", range=[-3, 103])
    return _fest(fig)
