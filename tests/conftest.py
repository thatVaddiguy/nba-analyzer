import pytest


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("COURT_REPLAY_DATA", str(tmp_path / "data"))
