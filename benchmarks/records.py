"""Read and write benchmark tables."""

import csv


def table(path):
    """Read complete rows while preserving explicitly blank values."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        if not header or not all(name.strip() for name in header):
            raise ValueError(f"{path}:1: missing column name")
        if len(set(header)) != len(header):
            raise ValueError(f"{path}:1: duplicate column name")
        rows = []
        for values in reader:
            if not values:
                continue
            if len(values) != len(header):
                raise ValueError(
                    f"{path}:{reader.line_num}: expected {len(header)} columns, got {len(values)}"
                )
            rows.append(dict(zip(header, values, strict=True)))
        return rows


def write(path, rows):
    with path.open("w", newline="") as sink:
        writer = csv.DictWriter(sink, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
