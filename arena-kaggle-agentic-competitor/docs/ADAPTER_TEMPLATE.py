"""Adapter template: copy this file, keep what your competition needs, delete the rest.

The kit works on one shape: a CSV file with an id column, input columns and, in the training file, ONE
target column that holds the class of each row. If a competition's files already look like that, it needs
no adapter. Otherwise this script turns the raw files into that shape:

    bash arena.sh new <name> --train <raw train file> --test <raw test file> --adapter <this file>

The same script runs on the training file, on the test file and inside a Kaggle notebook (on the hidden
test rows), so write it for a file that may or may not have the target columns.

Rules (the kit checks them when the competition is created and says what is wrong):
  1. One row out for every row in, in the same order.
  2. A row's output depends on that row only. Nothing is fitted, counted, sorted or averaged across rows.
     (Anything that learns from the data belongs to the model, not here.)
  3. Only pandas, numpy and the standard library. No other file is read.
  4. Prefer adding columns to removing them: the model can still use the originals.
"""
import pandas as pd


def one_hot_to_class(df, columns, name):
    """Several 0/1 columns, exactly one of them 1 in every row -> one column holding the name of that column.
    Does nothing when the columns are absent (the test file)."""
    if not set(columns) <= set(df.columns):
        return df
    if not (df[columns].sum(axis=1) == 1).all():
        raise ValueError(f"some rows do not have exactly one 1 among {columns}")
    df[name] = df[columns].idxmax(axis=1)
    return df.drop(columns=columns)


def join_text(df, columns, name):
    """Several text columns -> one text column, each part under its own heading, the originals kept."""
    parts = [f"[{c}]\n" + df[c].fillna("").astype(str) for c in columns]
    df[name] = parts[0]
    for part in parts[1:]:
        df[name] = df[name] + "\n\n" + part
    return df


def adapt(df):
    # A file that only needs converting (for example .parquet to .csv): return df unchanged.
    #
    # Examples; the column names are placeholders:
    # df = one_hot_to_class(df, ["is_a", "is_b", "is_c"], "label")
    # df = join_text(df, ["question", "answer_1", "answer_2"], "text")
    # df = df.rename(columns={"Id": "id"})
    return df
