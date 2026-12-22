"""Hand labels: the sample, the scores and their margins, the labels file, and the local page's API."""

import json
import random

import polars as pl
import pytest
from starlette.testclient import TestClient

from jcol import evaluate
from jcol.cli import cli
from jcol.review import Labels, Review, _difference, _interval
from jcol.review_app import build

BOOK = {"version": 1, "inputs": ["text"], "columns": [
    {"name": "fraud", "kind": "binary", "definition": "Alleges fraud."},
    {"name": "topic", "kind": "category", "definition": "Main topic.", "options": ["card", "loan", "other"]},
    {"name": "tone", "kind": "scale", "definition": "Tone.", "options": ["calm", "upset", "furious"]}]}
ONE = BOOK | {"columns": BOOK["columns"][:1]}


def coded(n=40):
    return pl.DataFrame({"text": [f"text {i}" for i in range(n)], "fraud": [0.9 if i % 4 == 0 else 0.1 for i in range(n)],
                         "topic": [("card", "loan", "other")[i % 3] for i in range(n)], "tone": [i % 3 * 0.9 for i in range(n)]})


@pytest.fixture
def path(tmp_path):
    return tmp_path / "book.labels.csv"


def fill(review, name, rows, wrong=()):
    for row in rows:
        predicted = review.predicted[name][row][0]
        review.label(row, name, next(c for c in review.choices(review.specs[name]) if c != predicted) if row in wrong else predicted)


def test_scores_known_agreement_and_corrected_shares(path):
    review = Review(coded(), ONE, Labels(path), sample=20)
    rows = review.order[:20]
    noes = [r for r in rows if review.predicted["fraud"][r][0] == "no"][:2]
    fill(review, "fraud", rows, wrong=noes)
    score = review.report()["columns"]["fraud"]
    assert (score["labeled"], score["agreement"]) == (20, 0.9)
    assert score["agreement_95"] == pytest.approx([0.699, 0.972], abs=0.001)  # Wilson, 18 of 20
    yes = score["shares"]["yes"]
    assert yes["model"] == 0.25 and yes["corrected"] == pytest.approx(0.25 + 2 / 20)  # over all 40 rows, not the sample
    assert yes["corrected_95"][0] < 0.25 < yes["corrected_95"][1]
    assert score["shares"]["no"]["corrected"] == pytest.approx(0.65)
    assert [(d["row_index"], d["label"], d["model"]) for d in score["disagreements"]] == [(r, "yes", "no") for r in noes]


def test_scale_scores_the_nearest_level_and_its_distance(path):
    review = Review(coded(), BOOK, Labels(path), columns=["tone"], sample=6)
    fill(review, "tone", review.order[:6])
    score = review.report()["columns"]["tone"]
    assert score["agreement"] == 1 and 0 < score["mae"] < 0.2


def test_margins_do_not_vanish_at_perfect_agreement_but_do_for_a_fully_labeled_table():
    assert _interval(30, 30)[0] == pytest.approx(0.8865, abs=0.001) and _interval(30, 30)[1] == 1
    assert _interval(0, 0) is None and _interval(3, 4, True) == [0.75, 0.75]
    low, high = _difference(0, 0, 30, False)
    assert low == -high and high > 0.1
    assert _difference(1, 0, 4, True) == (0.25, 0.25)


def test_ranges_cover_the_truth_about_as_often_as_they_claim():
    rng = random.Random(1)
    pairs = [(rng.random() < 0.3, rng.random() < 0.15) for _ in range(2000)]  # truth, whether the model is wrong
    pairs = [(truth, truth != flipped) for truth, flipped in pairs]
    accuracy = sum(t == m for t, m in pairs) / len(pairs)
    shift = sum(t - m for t, m in pairs) / len(pairs)
    hits, trials = [0, 0], 1500
    for _ in range(trials):
        sample = rng.sample(pairs, 50)
        low, high = _interval(sum(t == m for t, m in sample), 50)
        hits[0] += low <= accuracy <= high
        low, high = _difference(sum(t and not m for t, m in sample), sum(m and not t for t, m in sample), 50, False)
        hits[1] += low <= shift <= high
    assert all(h / trials > 0.93 for h in hits)


def test_labels_carry_over_to_a_rerun_and_to_reordered_rows(path):
    table = coded()
    review = Review(table, ONE, Labels(path), sample=10)
    fill(review, "fraud", review.order[:10], wrong=review.order[:3])
    assert review.report()["columns"]["fraud"]["agreement"] == 0.7
    better = table.with_columns(pl.Series("fraud", [
        1 - v if r in review.order[:3] else v for r, v in enumerate(table["fraud"])]))
    edited = json.loads(json.dumps(ONE))
    edited["columns"][0]["definition"] = "Alleges fraud, including identity theft."
    assert evaluate(better, edited, labels=path)["review"]["columns"]["fraud"]["agreement"] == 1
    again = Review(table.reverse(), ONE, Labels(path))
    assert sum(again.entry("fraud", r) is not None for r in range(40)) == 10


def test_only_the_unbroken_start_of_the_sample_is_scored(path):
    review = Review(coded(), ONE, Labels(path), sample=20)
    fill(review, "fraud", [*review.order[:4], *review.order[6:9]])
    assert review.report()["columns"]["fraud"]["labeled"] == 4
    fill(review, "fraud", review.order[4:6])
    assert review.report()["columns"]["fraud"]["labeled"] == 9


def test_skips_are_left_out_and_reported(path):
    review = Review(coded(), ONE, Labels(path))
    review.label(review.order[0], "fraud", None)
    fill(review, "fraud", review.order[1:5])
    score = Review(coded(), ONE, Labels(path)).report()["columns"]["fraud"]
    assert (score["labeled"], score["skipped"]) == (4, 1)


def test_changes_after_the_results_are_counted_and_cannot_drop_a_row(path):
    review = Review(coded(), ONE, Labels(path))
    first, second = review.order[:2]
    fill(review, "fraud", [first, second], wrong=[first])
    review.label(first, "fraud", review.predicted["fraud"][first][0])  # before the results: an ordinary correction
    assert review.reveal()["columns"]["fraud"]["revised_after_results"] == 0
    review = Review(coded(), ONE, Labels(path))  # the reveal is remembered by the file
    fill(review, "fraud", [second], wrong=[second])
    assert review.report()["columns"]["fraud"]["revised_after_results"] == 1
    with pytest.raises(ValueError, match="skipped"):
        review.label(second, "fraud", None)


def test_rows_without_answers_are_not_sampled_and_removed_options_are_asked_again(path):
    table = coded(9).with_columns(pl.Series("topic", ["card", None, *["loan"] * 7]))
    review = Review(table, BOOK, Labels(path), columns=["topic"])
    assert len(review.order) == review.size == 8 and 1 not in review.order
    fill(review, "topic", review.order)
    narrower = {**BOOK, "columns": [BOOK["columns"][1] | {"options": ["card", "other"]}]}
    renamed = table.with_columns(pl.col("topic").replace({"loan": "other"}))
    assert Review(renamed, narrower, Labels(path)).entry("topic", 5) is None
    with pytest.raises(ValueError, match="no row"):
        Review(table.with_columns(topic=pl.lit(None, pl.String)), BOOK, Labels(path), columns=["topic"])


def test_labels_files_keep_other_entries_and_reject_other_csvs(path):
    first = Review(coded(), ONE, Labels(path))
    first.label(3, "fraud", "yes")
    second = Review(coded(), BOOK, Labels(path), columns=["topic"])
    second.label(3, "topic", "loan")
    assert {c for c, _ in Labels(path).entries} == {"fraud", "topic"}
    path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="not a jcol labels file"):
        Labels(path)
    with pytest.raises(ValueError, match="no such labels"):
        evaluate(coded(), ONE, labels=path.with_name("absent.csv"))


def test_page_api_hides_the_answer_until_results(path):
    review = Review(coded(), BOOK, Labels(path), sample=2)
    with TestClient(build(review, source="coded.csv"), base_url="http://127.0.0.1:8766") as client:
        assert "jcol review" in client.get("/").text
        state = client.get("/api/review").json()
        assert len(state["rows"]) == 2 and [c["kind"] for c in state["columns"]] == ["binary", "category", "scale"]
        row = state["rows"][0]
        assert client.get(f"/api/row/{row}").json() == {
            "inputs": {"text": f"text {row}"}, "answers": {"fraud": None, "topic": None, "tone": None}}
        assert client.post("/api/label", json={"row": row, "column": "fraud", "label": "yes"}).json() == {"ok": True}
        for bad in ({"row": row, "column": "fraud", "label": "maybe"}, {"row": 99, "column": "fraud", "label": "yes"},
                    {"row": row, "column": "nope", "label": "yes"}, {"row": row}, []):
            assert client.post("/api/label", json=bad).status_code == 400
        assert client.get("/api/row/99").status_code == 404
        assert client.post("/api/results").json()["columns"]["fraud"]["labeled"] == 1
        assert Labels(path).entries["fraud", review.keys[row]].status == "shown"
        assert len(client.post("/api/more").json()["rows"]) == 27
        assert client.post("/api/results", headers={"Origin": "https://evil.example"}).status_code == 403


def test_command_reviews_then_reports_and_evaluate_reads_the_labels(tmp_path, monkeypatch, capsys):
    from jcol import review_app

    table, book = tmp_path / "coded.csv", tmp_path / "book.json"
    coded().write_csv(table)
    book.write_text(json.dumps(BOOK))
    monkeypatch.setattr(review_app, "serve", lambda review, **kw: fill(review, "fraud", review.order[:5]))
    cli(["review", str(table), "--codebook", str(book), "--columns", "fraud", "--json"])
    out = capsys.readouterr()
    assert json.loads(out.out)["data"]["columns"]["fraud"]["agreement"] == 1
    assert "fraud: agrees with your labels on 100% of 5 rows (95% interval 57% to 100%)" in out.err
    labels = tmp_path / "book.labels.csv"
    cli(["evaluate", str(table), "--codebook", str(book), "--labels", str(labels)])
    assert list(json.loads(capsys.readouterr().out)["review"]["columns"]) == ["fraud"]
    for bad in (["--sample", "0"], ["--columns", "nope"], ["--labels", str(table)]):
        with pytest.raises(SystemExit) as stop:
            cli(["review", str(table), "--codebook", str(book), *bad])
        assert stop.value.code == 1
