import pytest

from whackamole.gen import generate, split_by_trajectory


@pytest.fixture(scope="session")
def corpus():
    return generate(n=300, seed=1234)


@pytest.fixture(scope="session")
def split(corpus):
    return split_by_trajectory(corpus, test_frac=0.2, seed=0)
