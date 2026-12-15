"""S5: the Streamlit app loads and re-solves when a slider moves."""
from streamlit.testing.v1 import AppTest

from conftest import ROOT


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_app_loads_and_resolves_on_slider_change():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    books_0428 = _metric(at, "California's books A (kt/day)")
    slider = next(s for s in at.sidebar.slider if s.label.startswith("Default rate"))
    slider.set_value(1.0).run()
    assert not at.exception, at.exception
    assert _metric(at, "California's books A (kt/day)") != books_0428
    phi = next(s for s in at.sidebar.slider if s.label.startswith("Reshuffle"))
    phi.set_value(1.0).run()
    assert not at.exception
    # phi = 1: books equal the CA-only books (reshuffling neutrality, P3)
    assert _metric(at, "California's books A (kt/day)") == "57.7"
