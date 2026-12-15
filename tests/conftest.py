from pathlib import Path

import pytest
import yaml

from leakage.data import load_network, network_from_dict
from leakage.model import ModelOptions

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tests" / "oracle"
STYLIZED = ROOT / "data" / "stylized"


def read_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="session")
def stylized():
    return load_network(STYLIZED, label="Stylized data, illustrative only")


@pytest.fixture(scope="session")
def toy_oracle():
    return read_yaml(ORACLE / "toy_case.yaml")


@pytest.fixture(scope="session")
def toy(toy_oracle):
    return network_from_dict(toy_oracle["network"])


@pytest.fixture(scope="session")
def toy_opts(toy_oracle):
    m = toy_oracle["model"]
    return ModelOptions(voll=m["voll"], wheel=m["wheel"])


@pytest.fixture(scope="session")
def seed_oracle():
    return read_yaml(ORACLE / "seed_regression.yaml")
