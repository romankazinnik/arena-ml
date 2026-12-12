"""Adapter for the Kaggle competition contradictory-my-dear-watson (written from docs/ADAPTER_TEMPLATE.py).

    bash arena.sh new watson --train train.csv --test test.csv --adapter contradictory-my-dear-watson_adapter.py

Raw files: every row holds two sentences, `premise` and `hypothesis`. The kit wants one text column.
This script joins them, row by row, into one column `text`, each under its own heading. The original columns
(also `lang_abv` and `language`) stay. Nothing is fitted, counted or sorted across rows.
"""


def join_text(df, columns, name):
    """Several text columns -> one text column, each part under its own heading, the originals kept."""
    parts = [f"[{c}]\n" + df[c].fillna("").astype(str) for c in columns]
    df[name] = parts[0]
    for part in parts[1:]:
        df[name] = df[name] + "\n\n" + part
    return df


def adapt(df):
    return join_text(df, ["premise", "hypothesis"], "text")
