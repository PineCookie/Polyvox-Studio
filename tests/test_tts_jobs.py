"""Synthesis as a job: takes queued in order, parts left as they finish, Cancel."""

import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from polyvox import jobs
from polyvox.engines import SynthesisResult
from polyvox.server import tts
from polyvox.server.app import create_app


@pytest.fixture
def client(service, training, tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "RESULTS", tmp_path / "results")
    return TestClient(create_app(service.settings, service, training))


def finished(client, job_id, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] != "running":
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} still running")


def test_a_take_is_spoken_as_a_job(client):
    started = client.post("/api/tts/jobs", data={"text": "hello", "seed": "7"})
    assert started.status_code == 202 and started.json()["kind"] == "tts"
    job = finished(client, started.json()["id"])
    assert job["state"] == "done" and job["result"]["seed"] == 7 and job["result"]["parts"] == 0
    take = client.get(f"/api/tts/jobs/{job['id']}/take")
    assert take.status_code == 200 and take.headers["content-type"] == "audio/wav"
    assert client.get(f"/api/tts/jobs/{job['id']}/part_0").status_code == 404
    assert client.get(f"/api/tts/jobs/{job['id']}/../x").status_code == 404


def test_parts_are_left_as_they_finish(client, monkeypatch):
    engine = client.app.state.studio.registry["voxcpm"]

    def speak_in_parts(req):
        for _ in range(3):
            req.on_part(np.zeros(2400, dtype=np.float32), 24000)
        return SynthesisResult(24000, np.zeros(7200, dtype=np.float32), 5)

    monkeypatch.setattr(engine, "synthesize", speak_in_parts)
    job = finished(client, client.post("/api/tts/jobs", data={"text": "one. two. three."}).json()["id"])
    assert (job["state"], job["result"]["parts"], job["done"]) == ("done", 3, 3)
    for i in range(3):
        assert client.get(f"/api/tts/jobs/{job['id']}/part_{i}").status_code == 200


def test_errors_before_queueing_are_answered_at_once(client):
    assert client.post("/api/tts/jobs", data={"text": "hi", "engine": "nope"}).status_code == 404
    assert client.post("/api/tts/jobs", data={"text": "hi", "options": "[1]"}).status_code == 422


def test_cancel_stops_a_take_between_steps(client, monkeypatch):
    engine = client.app.state.studio.registry["voxcpm"]
    steps = []

    def endless(req):
        while True:  # an engine's generation loop, calling the checkpoint each step
            steps.append(1)
            jobs.checkpoint()
            time.sleep(0.01)

    monkeypatch.setattr(engine, "synthesize", endless)
    job_id = client.post("/api/tts/jobs", data={"text": "hello"}).json()["id"]
    while not steps:
        time.sleep(0.01)
    client.post(f"/api/jobs/{job_id}/cancel")
    assert finished(client, job_id)["state"] == "cancelled"
    # The queue moved on: the next take is spoken.
    monkeypatch.setattr(engine, "synthesize", lambda req: SynthesisResult(24000, np.zeros(10, np.float32), 1))
    assert finished(client, client.post("/api/tts/jobs", data={"text": "next"}).json()["id"])["state"] == "done"


def test_turns_go_in_order_and_a_cancelled_wait_gives_its_turn_up():
    turns = jobs.Turns()
    order: list[str] = []
    first_in = threading.Event()
    release = threading.Event()

    def first():
        with turns.turn():
            first_in.set()
            release.wait(5)
            order.append("first")

    def cancelled():
        def waiting(ahead):
            raise jobs.JobCancelled()

        with pytest.raises(jobs.JobCancelled), turns.turn(waiting):
            order.append("never")

    def later(name):
        with turns.turn():
            order.append(name)

    threads = [threading.Thread(target=first)]
    threads[0].start()
    first_in.wait(5)
    cancelled()  # waits behind first, gives up
    for name in ("second", "third"):
        threads.append(threading.Thread(target=later, args=(name,)))
        threads[-1].start()
        time.sleep(0.05)  # asked in this order
    release.set()
    for thread in threads:
        thread.join(5)
    assert order == ["first", "second", "third"]
