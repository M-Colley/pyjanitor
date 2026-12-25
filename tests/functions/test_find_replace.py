import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal


@pytest.fixture
def df():
    return pd.DataFrame({"a": [1, np.nan, 3], "b": [2, 3, 1], "c": [2, np.nan, 2]})


@pytest.mark.functions
def test_find_replace_single(df):
    assert df["a"].iloc[2] == 3
    df.find_replace(a={3: 5})
    assert df["a"].iloc[2] == 5

    assert sum(df["c"] == 2) == 2
    assert sum(df["c"] == 5) == 0
    df.find_replace(c={2: 5})
    assert sum(df["c"] == 2) == 0
    assert sum(df["c"] == 5) == 2


@pytest.mark.functions
def test_find_replace_null_raises_error(df):
    with pytest.raises(ValueError):
        df.find_replace(a={np.nan: 5})


@pytest.fixture
def df_orders():
    return pd.DataFrame(
        {
            "customer": ["Mary", "Tom", "Lila"],
            "order": ["ice coffee", "lemonade", "regular coffee"],
        }
    )


@pytest.mark.functions
def test_find_replace_regex(df_orders):
    df_orders.find_replace(order={"coffee$": "latte"}, match="regex")
    assert df_orders["order"].iloc[0] == "latte"
    assert df_orders["order"].iloc[1] == "lemonade"
    assert df_orders["order"].iloc[-1] == "latte"


@pytest.mark.functions
def test_find_replace_regex_match_raises_error(df_orders):
    with pytest.raises(ValueError):
        df_orders.find_replace(order={"lemonade": "orange juice"}, match="bla")


@pytest.mark.functions
def test_find_replace_exact_preserves_unmapped_values(df_orders):
    """Test that values not in the mapper are preserved, not converted to NaN."""
    df_orders.find_replace(
        order={"ice coffee": "latte", "regular coffee": "latte"}, match="exact"
    )
    assert df_orders["order"].iloc[0] == "latte"
    assert df_orders["order"].iloc[1] == "lemonade"  # unmapped value preserved
    assert df_orders["order"].iloc[2] == "latte"


@pytest.mark.functions
@pytest.mark.parametrize(
    "values, mapper",
    [
        ([5, 4, 3], {5: 0}),
        ([True, False], {True: False}),
        (["a", "b"], {"a": None}),
        ([1, 2], {1: np.nan}),
        (["a", "b"], {"a": 1}),
    ],
)
def test_find_replace_exact_matches_pandas(values, mapper):
    """Exact matching keeps the dtype and replaces with missing values."""
    result = pd.DataFrame({"a": values}).find_replace(a=mapper)
    assert_series_equal(result["a"], pd.Series(values, name="a").replace(mapper))


@pytest.mark.functions
def test_find_replace_exact_categorical_new_value():
    """A categorical column accepts a value that is not a category."""
    df = pd.DataFrame({"a": pd.Categorical(["a", "b"])})
    result = df.find_replace(a={"a": "z"})
    assert result["a"].tolist() == ["z", "b"]
