import hashlib
import json
from io import BytesIO
from unittest.mock import Mock

import pytest

from scripts import bootstrap
from src import diagnostics
from src.config import MODEL_FILES


@pytest.mark.parametrize("filename", MODEL_FILES)
def test_model_file_pins_are_complete_sha256_digests(filename):
    _, digest = MODEL_FILES[filename]
    assert len(digest) == hashlib.sha256().digest_size * 2
    assert len(bytes.fromhex(digest)) == hashlib.sha256().digest_size


def test_license_decline_leaves_no_record(tmp_path, monkeypatch):
    record = tmp_path / "license-acceptance.json"
    monkeypatch.setattr(bootstrap, "LICENSE_RECORD", record)
    monkeypatch.setattr(diagnostics, "LICENSE_RECORD", record)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(RuntimeError, match="not accepted"):
        bootstrap.confirm_license()
    assert not record.exists()


def test_license_record_applies_only_to_pinned_revisions(tmp_path, monkeypatch):
    record = tmp_path / "license-acceptance.json"
    monkeypatch.setattr(bootstrap, "LICENSE_RECORD", record)
    monkeypatch.setattr(diagnostics, "LICENSE_RECORD", record)
    prompt = Mock(return_value="ACCEPT")
    monkeypatch.setattr("builtins.input", prompt)
    bootstrap.confirm_license()
    assert diagnostics.license_accepted()
    bootstrap.confirm_license()
    prompt.assert_called_once()
    record.write_text(json.dumps({"model_revision": "old"}), encoding="utf-8")
    assert not diagnostics.license_accepted()


def test_download_keeps_existing_file_on_bad_checksum(tmp_path, monkeypatch):
    target = tmp_path / "model"
    target.write_bytes(b"old")
    monkeypatch.setattr(bootstrap, "urlopen", lambda *args, **kwargs: BytesIO(b"new"))
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        bootstrap.download("https://example.invalid/assets", target, "bad")
    assert target.read_bytes() == b"old"
    assert not (tmp_path / "model.part").exists()
    bootstrap.download("https://example.invalid/assets", target, hashlib.sha256(b"new").hexdigest())
    assert target.read_bytes() == b"new"
