import pytest


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("COURT_REPLAY_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("COURT_REPLAY_REDIS", raising=False)
    monkeypatch.delenv("COURT_REPLAY_INFERENCE", raising=False)
    from court_replay.inference.service import reset_shared
    from court_replay.jobs import set_queue

    # A fresh job queue (and job history file) per test.
    set_queue(None)
    yield
    set_queue(None)
    reset_shared()
