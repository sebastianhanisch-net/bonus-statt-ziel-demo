"""Presets und Permalink: Grenzen, Einrasten, ungültige Werte."""

import pytest

import bsz_constants as C
import bsz_presets as P


def test_jedes_preset_setzt_jeden_regler_in_den_grenzen():
    for name, pr in C.PRESETS.items():
        assert set(pr) == set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP
        assert C.RASTER_MIN <= pr["raster"] <= C.RASTER_MAX and pr["p"] in C.P_WERTE and 0 <= pr["seed"] <= C.SEED_MAX
        assert C.B_MIN <= pr["b"] <= C.B_MAX and abs(pr["b"] / C.B_SCHRITT - round(pr["b"] / C.B_SCHRITT)) < 1e-9 and pr["form"] in C.FORMEN


def test_die_presets_sind_verschieden():
    werte = [tuple(sorted((k, str(v)) for k, v in p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)


@pytest.mark.parametrize("roh,soll", [("0.13", 0.1), ("0.16", 0.2), ("9", 0.2), ("-3", 0.0), ("0.1", 0.1)])
def test_p_rastet_auf_das_gitter_ein(roh, soll):
    assert P.SETTING_SPECS["p_slider"].caster(roh) == soll


@pytest.mark.parametrize("roh,soll", [("3.1", 3.0), ("3.13", 3.25), ("7", 6.0), ("-2", 0.0), ("2.236", 2.25)])
def test_bonus_rastet_auf_das_viertelgitter_ein(roh, soll):
    assert P.SETTING_SPECS["b_slider"].caster(roh) == soll


def test_raster_und_seed_und_form():
    assert P.SETTING_SPECS["raster_slider"].caster("9.4") == 9 and P.SETTING_SPECS["seed_input"].caster("12") == 12
    assert P.SETTING_SPECS["form_select"].caster("pot") == "pot"
    with pytest.raises(ValueError):
        P.SETTING_SPECS["form_select"].caster("quatsch")


def test_unsinnige_werte_werden_abgelehnt():
    for key in ("raster_slider", "p_slider", "seed_input", "b_slider"):
        for roh in ("abc", "nan", "inf"):
            with pytest.raises(ValueError):
                P.SETTING_SPECS[key].caster(roh)


def test_jeder_setting_spec_hat_einen_eigenen_adressparameter():
    params = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(set(params)) == len(params)
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
