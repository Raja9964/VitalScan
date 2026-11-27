from pathlib import Path

from vitalscan.data import parse_heart, parse_kidney
from vitalscan.schema import feature_names

FIXTURES = Path(__file__).parent / "fixtures"


def test_kidney_quirks_are_cleaned():
    df = parse_kidney((FIXTURES / "kidney_sample.arff").read_text())
    assert df.shape == (4, 25)
    assert list(df.columns[:-1]) == feature_names("kidney")
    # trailing tab on "ckd\t" and the stray tab before "no" must not break the labels
    assert df["target"].tolist() == [1, 1, 1, 0]
    assert df["cad"].tolist() == [0, 0, 0, 0]
    # "?" becomes NaN, everything else is numeric
    assert df["sg"].isna().tolist() == [True, False, False, False]
    assert all(kind in "fi" for kind in df.dtypes.map(lambda t: t.kind))


def test_heart_target_is_binary():
    df = parse_heart((FIXTURES / "heart_sample.data").read_text())
    assert df["target"].tolist() == [0, 1, 0]
    assert int(df["thal"].isna().sum()) == 1
