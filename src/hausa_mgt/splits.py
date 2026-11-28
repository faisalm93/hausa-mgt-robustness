"""Headline-grouped splitting helper.

The paper reports an 80/10/10 headline-grouped split. The exact original
split assignment is not provided in the paper text; use the released split
manifest if available for strict reproduction.
"""
from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split


def grouped_headline_split(
    df: pd.DataFrame,
    group_col: str = "headline_id",
    train_size: float = 0.8,
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_size + val_size + test_size - 1.0) > 1e-9:
        raise ValueError("train_size + val_size + test_size must equal 1")
    if group_col not in df:
        raise KeyError(f"Missing group column: {group_col}")
    groups = pd.Series(df[group_col].drop_duplicates().to_list())
    train_groups, remainder = train_test_split(
        groups, train_size=train_size, random_state=seed, shuffle=True
    )
    relative_test = test_size / (val_size + test_size)
    val_groups, test_groups = train_test_split(
        remainder, test_size=relative_test, random_state=seed, shuffle=True
    )
    train = df[df[group_col].isin(set(train_groups))]
    val = df[df[group_col].isin(set(val_groups))]
    test = df[df[group_col].isin(set(test_groups))]
    return train.copy(), val.copy(), test.copy()
