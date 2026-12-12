"""
LogPulse API.

REST for everything a run produced, plus a WebSocket that replays recent events
and then streams live ones (agent steps, model calls, findings, heartbeats).

Run from the repo root:
    .venv/Scripts/python -m uvicorn backend.main:app --port 8000 --reload --reload-dir backend
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from . import advisor, events, live, llm, pipeline, search, store
from .config import DATASETS, ROOT
from .sentinel import DETECTOR_INFO

RUNS: dict[str, dict] = {}
TASKS: dict[str, asyncio.Task] = {}  # live run tasks, so a human can stop them


def _ollama_rss_mb() -> int | None:
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            if p.info["name"] and "ollama" in p.info["name"].lower():
                total += p.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total / 2**20) if total else None


async def _heartbeat() -> None:
    while True:
        await asyncio.sleep(5)
        vm = psutil.virtual_memory()
        await events.publish({
            "type": "heartbeat",
            "cpu_pct": psutil.cpu_percent(interval=None),
            "mem_pct": vm.percent,
            "ollama_rss_mb": _ollama_rss_mb(),
            "runs": {k: v["status"] for k, v in RUNS.items()},
        })


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    events.bind_loop(asyncio.get_running_loop())
    psutil.cpu_percent(interval=None)
    hb = asyncio.create_task(_heartbeat())
    yield
    hb.cancel()


app = FastAPI(title="LogPulse", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _ds(ds: str) -> str:
    if not store.exists(ds):
        raise HTTPException(404, f"Unknown dataset '{ds}'. Known: {', '.join(DATASETS)}")
    return ds


# ---------------------------------------------------------------- system

@app.get("/api/health")
async def health():
    return {"ok": True, "ollama": await llm.health(), "time": time.time()}


@app.get("/api/topology")
def topology():
    return {**pipeline.TOPOLOGY, "detectors": DETECTOR_INFO}


@app.get("/api/usage")
def usage_summary():
    from . import usage
    return usage.summary()


@app.get("/api/audit")
def audit(limit: int = Query(500, le=5000)):
    return {"events": events.history(limit), "chain": events.verify_chain()}


# ---------------------------------------------------------------- datasets

@app.get("/api/datasets")
def datasets():
    return [{**store.status(ds), "run": RUNS.get(ds)} for ds in DATASETS]


@app.post("/api/datasets/{ds}/run")
async def run(ds: str, force_ingest: bool = False):
    _ds(ds)
    if RUNS.get(ds, {}).get("status") == "running":
        raise HTTPException(409, f"A run on {ds} is already in progress")
    RUNS[ds] = {"status": "running", "started": time.time(), "error": None}

    async def go() -> None:
        try:
            res = await pipeline.run(ds, force_ingest=force_ingest)
            RUNS[ds].update(status="done", run_id=res["run_id"], finished=time.time())
        except asyncio.CancelledError:
            RUNS[ds].update(status="stopped", finished=time.time())
        except Exception as e:  # surfaced to the UI as-is
            RUNS[ds].update(status="failed", error=f"{type(e).__name__}: {e}"[:400], finished=time.time())
        finally:
            TASKS.pop(ds, None)

    TASKS[ds] = asyncio.create_task(go())
    return RUNS[ds]


@app.post("/api/datasets/{ds}/stop")
async def stop(ds: str):
    """Human stop: cancels the run. The graph halts at once; an open model
    stream is closed (Ollama stops generating). A CPU step already running in a
    worker thread finishes in the background, but its result is discarded."""
    _ds(ds)
    task = TASKS.get(ds)
    if not task or task.done():
        raise HTTPException(409, f"No run on {ds} to stop")
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    return RUNS[ds]


class ReviewIn(BaseModel):
    approve: bool
    note: str | None = None


@app.get("/api/datasets/{ds}/review")
def review_state(ds: str):
    _ds(ds)
    return {"pending": pipeline.PENDING.get(ds), "advice": advisor.load(ds)}


@app.post("/api/datasets/{ds}/review")
def review(ds: str, body: ReviewIn):
    """The human gate: approve the recommended actions, or reject them with a note."""
    _ds(ds)
    if not body.approve and not (body.note or "").strip():
        raise HTTPException(422, "Say why you reject, so the Advisor can rethink")
    try:
        return pipeline.submit_review(ds, body.approve, (body.note or "").strip()[:500] or None)
    except KeyError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/api/datasets/{ds}/forecast")
def forecast(ds: str):
    return store.forecast(_ds(ds)) or {}


@app.get("/api/datasets/{ds}/advice")
def advice(ds: str):
    return advisor.load(_ds(ds)) or {}


# ---------------------------------------------------------------- live detection replay

@app.get("/api/datasets/{ds}/live")
def live_status(ds: str):
    return {**live.status(_ds(ds)), "marks": live.marks(ds)}


@app.post("/api/datasets/{ds}/live/start")
async def live_start(ds: str, start: int = 0, speed: float = Query(8.0, ge=0.5, le=60)):
    _ds(ds)
    if not store.status(ds)["analyzed"]:
        raise HTTPException(409, "Run the agents on this dataset once first")
    return live.start(ds, start, speed)


@app.post("/api/datasets/{ds}/live/stop")
def live_stop(ds: str):
    return live.stop(_ds(ds))


@app.post("/api/datasets/{ds}/live/speed")
def live_speed(ds: str, speed: float = Query(..., ge=0.5, le=60)):
    return live.set_speed(_ds(ds), speed)


@app.get("/api/datasets/{ds}/live/report")
def live_report(ds: str):
    r = live.report(_ds(ds))
    if r is None:
        raise HTTPException(404, "No live replay yet: start live detection first")
    return r


@app.get("/api/datasets/{ds}/live/export")
def live_export(ds: str, kind: str = Query("windows", pattern="^(windows|alerts)$")):
    text = live.export_csv(_ds(ds), kind)
    if text is None:
        raise HTTPException(404, "No live replay yet: start live detection first")
    from fastapi.responses import Response
    return Response(text, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{ds}_live_{kind}.csv"'})


@app.get("/api/datasets/{ds}/live/alerts/{aid}")
def live_alert(ds: str, aid: str):
    a = live.alert(_ds(ds), aid)
    if not a:
        raise HTTPException(404, f"No live alert {aid} in the current replay")
    return a


@app.get("/api/datasets/{ds}")
def dataset(ds: str):
    return {**store.status(_ds(ds)), "run": RUNS.get(ds)}


@app.get("/api/datasets/{ds}/windows")
def windows(ds: str):
    return store.windows(_ds(ds))


@app.get("/api/datasets/{ds}/components")
def components(ds: str, top: int = 6):
    return store.component_windows(_ds(ds), top)


@app.get("/api/datasets/{ds}/templates")
def templates(ds: str):
    return store.templates(_ds(ds))


@app.get("/api/datasets/{ds}/templates/{tid}/series")
def template_series(ds: str, tid: int):
    return store.template_series(_ds(ds), tid)


@app.get("/api/datasets/{ds}/metrics")
def metrics(ds: str):
    return store.metrics(_ds(ds))


@app.get("/api/datasets/{ds}/anomalies")
def anomalies(ds: str, detector: str | None = None, severity: str | None = None,
              limit: int = Query(200, le=2000)):
    return store.anomalies(_ds(ds), detector, severity, limit)


@app.get("/api/datasets/{ds}/anomalies/{aid}")
def anomaly(ds: str, aid: str):
    a = store.anomaly(_ds(ds), aid)
    if not a:
        raise HTTPException(404, f"No anomaly {aid}")
    return store.anomaly_detail(ds, a)


@app.get("/api/datasets/{ds}/incidents")
def incidents(ds: str, limit: int = Query(200, le=2000)):
    return store.incidents(_ds(ds), limit)


@app.get("/api/datasets/{ds}/incidents/{iid}")
def incident(ds: str, iid: str):
    inc = store.incident_detail(_ds(ds), iid)
    if not inc:
        raise HTTPException(404, f"No incident {iid}")
    return inc


@app.get("/api/datasets/{ds}/templates/{tid}")
def template(ds: str, tid: int):
    t = store.template_detail(_ds(ds), tid)
    if not t:
        raise HTTPException(404, f"No template T{tid}")
    return t


@app.get("/api/datasets/{ds}/metrics/{mid}")
def metric(ds: str, mid: str):
    m = store.metric_detail(_ds(ds), mid)
    if not m:
        raise HTTPException(404, f"No metric {mid}")
    return m


@app.get("/api/datasets/{ds}/evaluation")
def evaluation(ds: str):
    return store.evaluation(_ds(ds)) or {}


@app.get("/api/datasets/{ds}/brief")
def brief(ds: str):
    return store.brief(_ds(ds)) or {}


@app.get("/api/datasets/{ds}/terrain")
def terrain(ds: str, cols: int = Query(72, ge=12, le=200), rows: int = Query(8, ge=2, le=14)):
    return store.terrain(_ds(ds), cols, rows)


@app.get("/api/datasets/{ds}/log")
def log(ds: str, at: str | None = None, after: int | None = None, before: int | None = None,
        level: str | None = None, component: str | None = None, q: str | None = None,
        limit: int = Query(200, le=500)):
    return {**store.log_page(_ds(ds), at, after, before, level, component, q, limit),
            "components": store.components_list(ds)}


@app.get("/api/datasets/{ds}/lines")
def lines(ds: str, ids: str | None = None, start: str | None = None, end: str | None = None,
          templates: str | None = None, session: str | None = None, errors: bool = False,
          limit: int = Query(50, le=500)):
    return store.lines(
        _ds(ds),
        ids=[int(x) for x in ids.split(",") if x.strip()] if ids else None,
        start=start, end=end,
        template_ids=[int(x) for x in templates.split(",") if x.strip()] if templates else None,
        session=session, errors_only=errors, limit=limit,
    )


# ---------------------------------------------------------------- live stream

@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    q = events.subscribe()
    try:
        await socket.send_json({"type": "__replay__", "events": events.history(300)})
        while True:
            ev = await q.get()
            await socket.send_json(ev)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        events.unsubscribe(q)


class Question(BaseModel):
    question: str


@app.post("/api/datasets/{ds}/ask")
async def ask(ds: str, q: Question):
    try:
        return await search.ask(_ds(ds), q.question)
    except llm.LLMError as e:
        raise HTTPException(503, str(e))


# ---------------------------------------------------------------- built frontend (optional)

DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else Path(DIST / "index.html"))
