"""Hand-label a random sample of a coded table, blind, and report how far to trust each column.

Labels are kept by the text that was judged, not by row number, so they still apply after a definition is
edited and the table is run again: the new answers are scored against the same labels at no cost.

Rows are offered in one fixed random order, and a column is scored on the unbroken run of answered rows at
the start of that order. That run is a random sample of the coded rows whenever the reviewer stops, which is
what the margins below assume.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl

from .codebook import Codebook
from .evaluation import _label, _missing
from .tables import atomic_path, row_texts, select_inputs

SEED = 70
Z = 1.959964  # 95% two-sided
# labeled: answered blind. shown: the model's answer has since been revealed. revised: changed after that.
STATUSES = ("labeled", "shown", "revised", "skipped")
FIELDS = {"text_sha256": pl.String, "row_index": pl.Int64, "column": pl.String, "label": pl.String, "status": pl.String}


@dataclass(frozen=True)
class Label:
    row: int  # where the text was first labeled, for people reading the file; not used to match
    label: str | None
    status: str


class Labels:
    """A CSV of human labels. Every change rewrites the file atomically, so stopping never loses one."""

    def __init__(self, path: str | Path, *, must_exist: bool = False):
        self.path = Path(path)
        self.entries: dict[tuple[str, str], Label] = {}
        if not self.path.exists():
            if must_exist:
                raise ValueError(f"no such labels file: {self.path}")
            return
        try:
            df = pl.read_csv(self.path, schema_overrides=FIELDS)
        except pl.exceptions.NoDataError:
            df = pl.DataFrame()
        if df.columns != list(FIELDS):
            raise ValueError(f"{self.path} is not a jcol labels file; its columns should be {', '.join(FIELDS)}")
        for sha, row, column, label, status in df.iter_rows():
            if sha is None or column is None or status not in STATUSES or (label is None) != (status == "skipped"):
                raise ValueError(f"{self.path} has an invalid entry for column {column!r}, row {row}")
            self.entries[column, sha] = Label(row, label, status)

    def save(self) -> None:
        rows = [(sha, e.row, column, e.label, e.status) for (column, sha), e in self.entries.items()]
        with atomic_path(self.path) as temporary:
            pl.DataFrame(rows, schema=FIELDS, orient="row").write_csv(temporary)


class Review:
    """The sample, the labels given so far, and what they say about each column."""

    def __init__(self, table: pl.DataFrame, codebook: Codebook | dict | str | Path, labels: Labels, *,
                 columns: list[str] | None = None, sample: int = 50, threshold: float = 0.5):
        if isinstance(sample, bool) or not isinstance(sample, int) or sample <= 0:
            raise ValueError("sample must be a positive integer")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        book = Codebook.load(codebook)
        self.table, self.labels, self.threshold = table, labels, threshold
        self.inputs = select_inputs(table, book.inputs)
        self.specs = {v.spec.name: v.spec for v in book.variables}
        if unknown := [name for name in columns or () if name not in self.specs]:
            raise ValueError(f"codebook has no column {unknown[0]!r}; its columns are {list(self.specs)}")
        if columns:
            self.specs = {name: spec for name, spec in self.specs.items() if name in columns}
        if missing := [name for name in self.specs if name not in table.columns]:
            raise ValueError(f"table has no column {missing[0]!r}; review the output of jcol run")
        self.predicted = {name: [self._predicted(spec, value) for value in table[name]]
                          for name, spec in self.specs.items()}
        self.keys = [hashlib.sha256(text.encode()).hexdigest() for text in row_texts(table, self.inputs)]
        order = list(range(table.height))
        random.Random(SEED).shuffle(order)
        self.order = [row for row in order if all(p[row] is not None for p in self.predicted.values())]
        if not self.order:
            raise ValueError("no row has an answer in every reviewed column; run the codebook first")
        self.size = min(len(self.order), max(sample, min(len(self.answered(name)) for name in self.specs)))

    def _predicted(self, spec, value) -> tuple[str, float | str] | None:
        """The model's answer as one of the choices the reviewer sees, and as stored."""
        if _missing(value):
            return None
        observed = _label(value, spec, gold=False)
        if spec.kind == "noul":
            return ("yes" if observed >= self.threshold else "no"), observed
        if spec.kind == "choice":
            return observed, observed
        return spec.options[math.floor(observed + 0.5)], observed

    @staticmethod
    def choices(spec) -> tuple[str, ...]:
        return ("yes", "no") if spec.kind == "noul" else spec.options

    def entry(self, name: str, row: int) -> Label | None:
        """The label for this row's text, unless the codebook no longer offers that choice."""
        found = self.labels.entries.get((name, self.keys[row]))
        if found and found.status != "skipped" and found.label not in self.choices(self.specs[name]):
            return None
        return found

    def answered(self, name: str) -> list[int]:
        """The rows this column is scored on, skipped ones included: the sample up to its first gap."""
        rows = []
        for row in self.order:
            if self.entry(name, row) is None:
                break
            rows.append(row)
        return rows

    def label(self, row: int, name: str, label: str | None) -> None:
        """Save one answer; None skips the row for this column."""
        if name not in self.specs:
            raise ValueError(f"no reviewed column {name!r}")
        if type(row) is not int or not 0 <= row < self.table.height:
            raise ValueError("no such row")
        if label is not None and label not in self.choices(self.specs[name]):
            raise ValueError(f"{name}: unknown label {label!r}")
        before = self.entry(name, row)
        if before and before.label == label:
            return
        seen = before is not None and before.status in ("shown", "revised")
        if seen and label is None:
            # Dropping a row because the model disagreed would inflate the score.
            raise ValueError("a row cannot be skipped after its answer was shown")
        status = "skipped" if label is None else "revised" if seen else "labeled"
        self.labels.entries[name, self.keys[row]] = Label(before.row if before else row, label, status)
        self.labels.save()

    def reveal(self) -> dict:
        """The report, recording that the reviewer has now seen the model's answers to these rows."""
        changed = False
        for name in self.specs:
            for row in self.answered(name):
                entry = self.entry(name, row)
                if entry.status == "labeled":
                    self.labels.entries[name, self.keys[row]] = replace(entry, status="shown")
                    changed = True
        if changed:
            self.labels.save()
        return self.report()

    def report(self) -> dict:
        return {"rows": self.table.height, "coded_rows": len(self.order), "threshold": self.threshold,
                "columns": {name: self._score(name) for name in self.specs},
                "interpretation": "Agreement with one set of human labels on a random sample of the coded rows. "
                                  "Ranges are 95% intervals for sampling error only; they do not cover "
                                  "mistakes in the labels."}

    def _score(self, name: str) -> dict:
        spec, predicted = self.specs[name], self.predicted[name]
        answered = [(row, self.entry(name, row)) for row in self.answered(name)]
        pairs = [(row, entry.label, predicted[row][0]) for row, entry in answered if entry.status != "skipped"]
        n, population = len(pairs), len(self.order)
        everything = n == population
        agree = sum(human == model for _, human, model in pairs)
        score = {"labeled": n, "skipped": len(answered) - n,
                 "revised_after_results": sum(e.status == "revised" for _, e in answered),
                 "agreement": agree / n if n else None, "agreement_95": _interval(agree, n, everything)}
        if spec.kind == "score":
            score["mae"] = (sum(abs(spec.options.index(human) - predicted[row][1]) for row, human, _ in pairs) / n
                            if n else None)
        score["shares"] = {}
        for choice in self.choices(spec):
            model_share = sum(predicted[row][0] == choice for row in self.order) / population
            missed = sum(human == choice != model for _, human, model in pairs)
            wrong = sum(model == choice != human for _, human, model in pairs)
            low, high = _difference(missed, wrong, n, everything) if n else (None, None)
            score["shares"][choice] = {
                "model": model_share,
                "corrected": _clip(model_share + (missed - wrong) / n) if n else None,
                "corrected_95": [_clip(model_share + low), _clip(model_share + high)] if n else None}
        score["disagreements"] = [{"row_index": row, "label": human, "model": model, "value": predicted[row][1]}
                                  for row, human, model in pairs if human != model]
        return score


def _clip(share: float) -> float:
    return min(1.0, max(0.0, share))


def _interval(k: int, n: int, everything: bool = False) -> list[float] | None:
    """Wilson's interval for a proportion: unlike the textbook one, 30 agreements in 30 is not a certainty."""
    if not n:
        return None
    p = k / n
    if everything:
        return [p, p]
    middle, spread = p + Z * Z / (2 * n), Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    scale = 1 + Z * Z / n
    return [0.0 if k == 0 else (middle - spread) / scale, 1.0 if k == n else (middle + spread) / scale]


def _difference(missed: int, wrong: int, n: int, everything: bool) -> tuple[float, float]:
    """An interval for (missed - wrong) / n, joining the two Wilson intervals (Newcombe's square-and-add)."""
    a, b = missed / n, wrong / n
    (a_low, a_high), (b_low, b_high) = _interval(missed, n, everything), _interval(wrong, n, everything)
    return a - b - math.hypot(a - a_low, b_high - b), a - b + math.hypot(a_high - a, b - b_low)
