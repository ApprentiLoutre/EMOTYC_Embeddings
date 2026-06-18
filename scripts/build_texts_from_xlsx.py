#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from openpyxl import load_workbook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract one text per line from an Excel column."
    )
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--column", default="TEXT")
    parser.add_argument("--sheet", default=None)
    return parser.parse_args()


def normalize_cell(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def main() -> None:
    args = parse_args()
    workbook = load_workbook(args.xlsx, read_only=True, data_only=True)
    worksheet = workbook[args.sheet] if args.sheet else workbook.active

    header_row = next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True))
    headers = [str(value).strip() if value is not None else "" for value in header_row]
    try:
        text_column_idx = headers.index(args.column)
    except ValueError as exc:
        raise SystemExit(
            f"Column {args.column!r} not found in {args.xlsx}. Available columns: {headers}"
        ) from exc

    texts: list[str] = []
    for row in worksheet.iter_rows(min_row=2, values_only=True):
        value = row[text_column_idx]
        if value is None:
            continue
        text = normalize_cell(value)
        if text:
            texts.append(text)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(texts) + "\n", encoding="utf-8")
    print(f"Wrote {len(texts)} texts to {args.output}")


if __name__ == "__main__":
    main()

