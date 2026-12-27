import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crimecast.config import Paths  # noqa: E402
from crimecast.ingest.synthetic import generate  # noqa: E402
from crimecast.pipeline import prepare  # noqa: E402


@pytest.fixture(scope="session")
def crimes():
    return generate(n_months=20, n_hotspots=10, base_monthly_burglaries=120, seed=7)


@pytest.fixture(scope="session")
def prepared(tmp_path_factory, crimes):
    paths = Paths(root=tmp_path_factory.mktemp("cc"))
    feats, spec = prepare(crimes, paths)
    return paths, feats, spec
