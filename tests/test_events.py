"""The event stream's watcher: what it sends, and when."""

import json
import threading

import pytest
from fastapi.testclient import TestClient

from polyvox.server.app import create_app
from polyvox.server.events import TRAINING_EVERY_S, Watcher, event


@pytest.fixture
def studio(service, training):
    return TestClient(create_app(service.settings, service, training)).app.state.studio


def kinds(changes):
    return [kind for kind, _ in changes]


def test_a_new_connection_gets_the_state_then_only_changes(studio):
    watcher = Watcher(studio)
    first = dict(watcher.changes(0.0))
    assert first["tts"]["phase"] == "idle"
    assert first["training"] is None
    assert first["status"] == {}
    assert watcher.changes(0.25) == []


def test_a_job_is_sent_when_it_changes(studio):
    watcher = Watcher(studio)
    watcher.changes(0.0)
    go = threading.Event()
    job = studio.jobs.start("export", "Export speaker_a", lambda j: go.wait(5) and {"clips": 3})
    (sent,) = [data for kind, data in watcher.changes(0.25) if kind == "job"]
    assert (sent["id"], sent["state"]) == (job.id, "running")
    assert watcher.changes(0.5) == []
    go.set()
    for _ in range(100):  # the job's thread finishes
        if job.state != "running":
            break
        threading.Event().wait(0.02)
    (sent,) = [data for kind, data in watcher.changes(0.75) if kind == "job"]
    assert (sent["state"], sent["result"]) == ("done", {"clips": 3})


def test_training_logs_are_sent_now_and_then_a_stop_at_once(studio, monkeypatch):
    activity = {"run": "speaker_a", "stopping": False, "logged": 100}
    monkeypatch.setattr(studio.training, "activity", lambda: dict(activity))
    watcher = Watcher(studio)
    assert "training" in kinds(watcher.changes(0.0))  # the run, at once
    activity["logged"] = 200
    assert "training" not in kinds(watcher.changes(0.5))  # logging: not yet
    assert dict(watcher.changes(TRAINING_EVERY_S + 0.1))["training"]["logged"] == 200
    activity["stopping"] = True
    assert dict(watcher.changes(TRAINING_EVERY_S + 0.2))["training"]["stopping"] is True
    monkeypatch.setattr(studio.training, "activity", lambda: None)
    assert dict(watcher.changes(TRAINING_EVERY_S + 0.3))["training"] is None  # the run ended


def test_events_are_sse_lines():
    text = event("tts", {"phase": "idle", "text": "示例"})
    assert text.startswith("event: tts\ndata: ") and text.endswith("\n\n")
    assert json.loads(text.split("data: ", 1)[1]) == {"phase": "idle", "text": "示例"}
