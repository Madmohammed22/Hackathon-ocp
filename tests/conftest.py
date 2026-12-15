import pytest

from cs_model.load import data_files


@pytest.fixture(scope="session")
def realdata():
    missing = [p for p in data_files().values() if not p.exists()]
    if missing:
        pytest.skip(f"Excel files not found: {missing}")
