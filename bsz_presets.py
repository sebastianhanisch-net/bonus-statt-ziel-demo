"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler der Seitenleiste stehen immer da (keine ausblendbaren Regler), deshalb braucht diese Demo kein KEPT-Muster. Die Regler der Abschnitte im Hauptbereich
(Lerner-Einstellung, Rutschen im Lerner, Knöpfe) stehen bewusst nicht in SETTING_SPECS: sie gehören zu einem Abschnitt, nicht zum Szenario."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import bsz_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _endlich(value) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(value)
    return x


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand)."""
    def cast(value):
        x = _endlich(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _raster_ganz(value) -> int:
    return int(round(_endlich(value)))


def _bonus(value) -> float:
    """Auf das Gitter 0, 0,25, … , 6 einrasten."""
    x = min(C.B_MAX, max(C.B_MIN, _endlich(value)))
    return round(C.B_MIN + math.floor((x - C.B_MIN) / C.B_SCHRITT + 0.5) * C.B_SCHRITT, 2)


def _form(value) -> str:
    text = str(value)
    if text not in C.FORMEN:
        raise ValueError(value)
    return text


def _seed(value) -> int:
    return int(_endlich(value))


SETTING_SPECS = {
    "raster_slider": SettingSpec("r", _raster_ganz, C.DEFAULT_RASTER, C.RASTER_MIN, C.RASTER_MAX),
    "p_slider": SettingSpec("p", _naechster(C.P_WERTE), C.DEFAULT_P, C.P_WERTE[0], C.P_WERTE[-1]),
    "seed_input": SettingSpec("seed", _seed, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "b_slider": SettingSpec("b", _bonus, C.DEFAULT_B, C.B_MIN, C.B_MAX),
    "form_select": SettingSpec("f", _form, C.DEFAULT_FORM),
}
PRESET_KEYS = {"raster": "raster_slider", "p": "p_slider", "seed": "seed_input", "b": "b_slider", "form": "form_select"}


def _standard(state_key):
    return SETTING_SPECS[state_key].default


def wert(state_key):
    """Aktueller Wert eines Reglers."""
    return st.session_state[state_key] if state_key in st.session_state else _standard(state_key)


def init_session_state_defaults():
    for state_key in SETTING_SPECS:
        if state_key not in st.session_state:
            st.session_state[state_key] = _standard(state_key)


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler der Seitenleiste."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(wert(state_key) == preset[preset_key_of[state_key]] for state_key in SETTING_SPECS):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
