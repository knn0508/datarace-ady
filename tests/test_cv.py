import pandas as pd
from src.common.cv import FOLDS, split


def test_no_overlap_and_no_future_in_train():
    df = pd.DataFrame({"trip_date": pd.date_range("2024-01-01", "2026-02-28").astype(str)})
    for k, f in FOLDS.items():
        tr, va = split(df, k)
        assert pd.to_datetime(tr["trip_date"]).max() <= pd.Timestamp(f["origin"])
        assert pd.to_datetime(va["trip_date"]).min() > pd.Timestamp(f["origin"])
        assert len(tr) and len(va)
