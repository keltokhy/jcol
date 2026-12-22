"""The local page behind `jcol review`: one row at a time, with the model's answer held back until the results."""

from __future__ import annotations

import json

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from .app import STATIC, LocalRequestsOnly
from .review import Review

KINDS = {"noul": "binary", "choice": "category", "score": "scale"}


def build(review: Review, *, source: str) -> Starlette:
    def state() -> dict:
        rows = review.order[:review.size]
        return {"source": source, "coded_rows": len(review.order), "rows": rows, "labels_file": str(review.labels.path),
                "columns": [{"name": name, "kind": KINDS[spec.kind], "definition": spec.definition,
                             "choices": list(review.choices(spec)), "descriptions": list(spec.descriptions)}
                            for name, spec in review.specs.items()],
                "answers": {name: [_answer(review.entry(name, row)) for row in rows] for name in review.specs}}

    async def index(request):
        return FileResponse(STATIC / "review.html", headers={"Cache-Control": "no-store"})

    async def read(request):
        return JSONResponse(state())

    async def row(request):
        """The inputs only. The model's answer is not sent, so the page cannot give it away."""
        i = request.path_params["i"]
        if i >= review.table.height:
            return JSONResponse({"error": "no such row"}, status_code=404)
        values = review.table.select(review.inputs).row(i, named=True)
        return JSONResponse({"inputs": {k: None if v is None else str(v) for k, v in values.items()},
                             "answers": {name: _answer(review.entry(name, i)) for name in review.specs}})

    async def label(request):
        try:
            body = await request.json()
            review.label(body["row"], body["column"], body["label"])
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except OSError as exc:
            return JSONResponse({"error": f"the label was not saved: {exc}"}, status_code=500)
        return JSONResponse({"ok": True})

    async def results(request):
        try:
            return JSONResponse(review.reveal())
        except OSError as exc:
            return JSONResponse({"error": f"the labels file could not be written: {exc}"}, status_code=500)

    async def more(request):
        review.size = min(len(review.order), review.size + 25)
        return JSONResponse(state())

    return Starlette(routes=[Route("/", index), Route("/api/review", read), Route("/api/row/{i:int}", row),
                             Route("/api/label", label, methods=["POST"]),
                             Route("/api/results", results, methods=["POST"]),
                             Route("/api/more", more, methods=["POST"])],
                     middleware=[Middleware(LocalRequestsOnly)])


def _answer(entry) -> dict | None:
    return None if entry is None else {"label": entry.label, "skipped": entry.status == "skipped"}


def serve(review: Review, *, source: str, port: int, open_browser: bool) -> None:
    import webbrowser

    import uvicorn

    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        uvicorn.run(build(review, source=source), host="127.0.0.1", port=port, log_level="warning")
    except KeyboardInterrupt:
        pass  # Ctrl-C is how a review ends; every label is already saved
