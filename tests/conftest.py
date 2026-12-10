import pytest

from src.data import load_data


@pytest.fixture(scope="session")
def data():
    """Carrega o CSV uma vez por sessão de testes: (X, y)."""
    return load_data()
