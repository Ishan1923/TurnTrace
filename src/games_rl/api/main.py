import asyncio
import json
import math
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from games_rl.api.state import RunStates
from games_rl.visualization.snapshot import Snapshot

app = FastAPI(title="RL-Playground", version="0.1.0")
app.state.runs = RunStates()


@app.get("/health")
def health_check():
    return {"status": "All good!"}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html", media_type="text/html")


@app.post("/tictactoe/play/")
async def play(frame: Snapshot):
    if (len(frame["board"]) != 9 or any(cell not in (-1, 0, 1) for cell in frame["board"])
            or frame["episode"] < 0 or not 0 <= frame["move"] <= 9
            or not math.isfinite(frame["reward"])
            or frame["done"] != (frame["current_player"] is None)
            or not 1 <= len(frame.get("run_id", "legacy")) <= 128):
        raise HTTPException(422, "Invalid Tic-Tac-Toe snapshot")
    return {"accepted": app.state.runs.publish(frame)}


@app.get("/tictactoe/events")
async def events(run_id: str | None = None):
    return StreamingResponse(event_stream(run_id), media_type="text/event-stream")


async def event_stream(run_id):
    last_sent = None
    while True:
        frame = app.state.runs.latest(run_id)
        if frame is not None and frame is not last_sent:
            last_sent = frame
            yield f"data: {json.dumps(frame)}\n\n"
        await asyncio.sleep(0.05)
