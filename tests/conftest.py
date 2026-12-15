import pytest

from cs_model.clean import clean_chemistry, clean_cs
from cs_model.features import build_table
from cs_model.load import data_files, load_chemistry, load_cs


@pytest.fixture(scope="session")
def realdata():
    missing = [p for p in data_files().values() if not p.exists()]
    if missing:
        pytest.skip(f"Excel files not found: {missing}")


@pytest.fixture(scope="session")
def clean_data(realdata):
    chem = {source: clean_chemistry(df, source)[0] for source, df in load_chemistry().items()}
    return chem, clean_cs(load_cs())[0]


@pytest.fixture
def a2_table(clean_data):
    return build_table(*clean_data, "A2")
