"""Gemeinsame Pfade und Einstellungen. BLAS auf einem Thread: muss vor dem ersten numpy-Import stehen (Setzen danach wirkt nicht)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def leerer_zwischenspeicher():
    """Der Zwischenspeicher der App (cache_resource) wird vor und nach jedem Test geleert, damit kein Test vom Vorgänger abhängt."""
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()
