"""Adapter for the Kaggle competition llm-classification-finetuning (written from docs/ADAPTER_TEMPLATE.py).

    bash arena.sh new llmcf --train train.csv --test test.csv --adapter llm-classification-finetuning_adapter.py

Raw files: `prompt`, `response_a`, `response_b` each hold one conversation as a JSON list of turns, and the
training file marks the result in three 0/1 columns. The kit wants one text column and one target column.

What this script does, row by row:
  1. the three 0/1 columns winner_model_a, winner_model_b, winner_tie become one column `winner` that holds the
     name of the column that was 1 (so the class names are Kaggle's own column names);
  2. each conversation is decoded from its JSON list into plain text, turns separated by a blank line;
  3. the three decoded texts are joined into one column `text`, each under its own heading.
The original columns stay. Nothing is fitted, counted or sorted across rows.
"""
import json


def one_hot_to_class(df, columns, name):
    """Several 0/1 columns, exactly one of them 1 in every row -> one column holding the name of that column.
    Does nothing when the columns are absent (the test file)."""
    if not set(columns) <= set(df.columns):
        return df
    if not (df[columns].sum(axis=1) == 1).all():
        raise ValueError(f"some rows do not have exactly one 1 among {columns}")
    df[name] = df[columns].idxmax(axis=1)
    return df.drop(columns=columns)


def turns(cell):
    """One conversation: a JSON list of turns -> the turns as plain text. Anything else is kept as it is."""
    if not isinstance(cell, str):
        return ""
    try:
        items = json.loads(cell)
    except ValueError:
        return cell
    if not isinstance(items, list):
        return cell
    return "\n\n".join("" if t is None else str(t) for t in items)


def adapt(df):
    df = one_hot_to_class(df, ["winner_model_a", "winner_model_b", "winner_tie"], "winner")
    parts = [f"[{c}]\n" + df[c].map(turns) for c in ("prompt", "response_a", "response_b")]
    df["text"] = parts[0] + "\n\n" + parts[1] + "\n\n" + parts[2]
    return df
