import subprocess
from unittest.mock import Mock

import pytest

from oil_production_forecast import storage


@pytest.mark.parametrize("state", ["missing", "deleted", "new", "unchanged"])
def test_restore_uses_kaggle_only_for_missing_snapshot(state, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    path = storage.DATABASE
    status = Mock(return_value='{"' + str(path) + '":"' + state + '"}')
    download = Mock()
    dvc = Mock()
    monkeypatch.setattr(storage.subprocess, "check_output", status)
    monkeypatch.setattr(storage, "download_data", download)
    monkeypatch.setattr(storage, "dvc", dvc)
    assert storage.restore(path, "data") == path
    if state == "missing":
        download.assert_called_once_with()
        dvc.assert_not_called()
    else:
        dvc.assert_called_once_with("pull", str(path), "-r", "data")
        download.assert_not_called()


def test_dvc_error_propagates(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    failure = Mock(side_effect=subprocess.CalledProcessError(1, "dvc status"))
    monkeypatch.setattr(storage.subprocess, "check_output", failure)
    with pytest.raises(subprocess.CalledProcessError):
        storage.restore(storage.DATABASE, "data")
