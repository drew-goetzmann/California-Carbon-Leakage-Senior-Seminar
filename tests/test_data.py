"""T8: the loader rejects bad data."""
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import STYLIZED
from leakage.data import DataError, load_network, scale_fuel_price, scale_lines


@pytest.fixture
def data_copy(tmp_path):
    dst = tmp_path / "data"
    shutil.copytree(STYLIZED, dst)
    return dst


def edit_csv(folder, name, fn):
    path = folder / f"{name}.csv"
    df = pd.read_csv(path)
    fn(df).to_csv(path, index=False)


def test_stylized_loads_with_expected_shape(stylized):
    assert stylized.regions == ["CA", "WEST"] and stylized.regulated == "CA"
    assert len(stylized.gens) == 31 and stylized.T == 24
    assert stylized.load.shape == (2, 24)
    # derived data: cost = hr * price + vom, rate = hr * co2 factor
    g = stylized.gens.set_index("name")
    assert g.at["WEST coal #1", "cost"] == pytest.approx(9.8 * 2.0 + 5.0)
    assert g.at["WEST coal #1", "co2_rate"] == pytest.approx(9.8 * 0.095)
    assert g.at["CA solar", "co2_rate"] == 0.0
    assert np.isfinite(stylized.energy).sum() == 2


def test_rejects_negative_capacity(data_copy):
    def f(df):
        df.loc[0, "cap_mw"] = -5
        return df
    edit_csv(data_copy, "generators", f)
    with pytest.raises(DataError, match="negative capacity"):
        load_network(data_copy)


def test_rejects_unknown_region(data_copy):
    def f(df):
        df.loc[3, "region"] = "MARS"
        return df
    edit_csv(data_copy, "generators", f)
    with pytest.raises(DataError, match="unknown region"):
        load_network(data_copy)


def test_rejects_unknown_line_region(data_copy):
    def f(df):
        df.loc[0, "to_region"] = "MARS"
        return df
    edit_csv(data_copy, "lines", f)
    with pytest.raises(DataError, match="lines: unknown region"):
        load_network(data_copy)


def test_rejects_missing_profile(data_copy):
    def f(df):
        df.loc[df.name == "CA solar", "profile"] = "sunshine"
        return df
    edit_csv(data_copy, "generators", f)
    with pytest.raises(DataError, match="missing profile 'sunshine'"):
        load_network(data_copy)


def test_rejects_duplicate_names(data_copy):
    def f(df):
        df.loc[1, "name"] = df.loc[0, "name"]
        return df
    edit_csv(data_copy, "generators", f)
    with pytest.raises(DataError, match="duplicate names"):
        load_network(data_copy)


def test_rejects_two_regulated_regions(data_copy):
    def f(df):
        df["regulated"] = True
        return df
    edit_csv(data_copy, "regions", f)
    with pytest.raises(DataError, match="exactly one region"):
        load_network(data_copy)


def test_rejects_missing_load_row(data_copy):
    edit_csv(data_copy, "load", lambda df: df.iloc[1:])
    with pytest.raises(DataError, match="missing demand"):
        load_network(data_copy)


def test_scaling_helpers(stylized):
    up = scale_fuel_price(stylized, "gas", 1.4)
    g0, g1 = stylized.gens.set_index("name"), up.gens.set_index("name")
    assert g1.at["CA gas CC #1", "cost"] == pytest.approx(6.6 * 4.5 * 1.4 + 3.0)
    assert g1.at["WEST coal #1", "cost"] == g0.at["WEST coal #1", "cost"]
    assert scale_lines(stylized, 0.5).lines["limit_mw"].tolist() == [6000, 4000]
