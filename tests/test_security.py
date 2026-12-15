"""Tests for local App Lock authentication, encrypted persistence, and dialogs."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
import pytest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

import ai_features
import dialogs
import main as app_module
import models
import security


def test_password_setup_verify_and_remove(tmp_path) -> None:
    sec_path = str(tmp_path / "security.json")
    assert not security.is_lock_enabled(sec_path)

    with pytest.raises(ValueError):
        security.setup_password("123", path=sec_path)

    cfg, key = security.setup_password("my-secret-pin", encrypt_at_rest=True, path=sec_path)
    assert key is not None
    assert cfg["auth_salt"] != cfg["enc_salt"]
    assert security.is_lock_enabled(sec_path)

    ok, verified_key = security.verify_password("my-secret-pin", path=sec_path)
    assert ok is True
    assert verified_key == key

    bad_ok, bad_key = security.verify_password("wrong-pin", path=sec_path)
    assert bad_ok is False
    assert bad_key is None

    security.remove_password_config(sec_path)
    assert not security.is_lock_enabled(sec_path)


def test_corrupt_security_config_is_reported(tmp_path) -> None:
    sec_path = tmp_path / "security.json"
    sec_path.write_text("{bad json", encoding="utf-8")

    res = security.load_security_config(str(sec_path))
    assert res.error is not None
    assert not security.is_lock_enabled(str(sec_path))


def test_kdf_needs_upgrade_compares_stored_parameters(tmp_path) -> None:
    sec_path = tmp_path / "security.json"
    assert security.kdf_needs_upgrade(str(sec_path)) is False

    security.setup_password("current-pass", path=str(sec_path))
    assert security.kdf_needs_upgrade(str(sec_path)) is False

    cfg = json.loads(sec_path.read_text(encoding="utf-8"))
    cfg["n"] = max(2, int(cfg["n"]) // 2)
    sec_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert security.kdf_needs_upgrade(str(sec_path)) is True

    cfg["kdf"] = "pbkdf2"
    sec_path.write_text(json.dumps(cfg), encoding="utf-8")
    assert security.kdf_needs_upgrade(str(sec_path)) is True


def test_malformed_kdf_parameters_fail_without_raising(tmp_path) -> None:
    sec_path = tmp_path / "security.json"
    sec_path.write_text(
        json.dumps(
            {
                "auth_salt": "AAAA",
                "auth_hash": "AAAA",
                "n": 3,
                "r": 8,
                "p": 1,
                "encrypt_at_rest": False,
            }
        ),
        encoding="utf-8",
    )
    assert security.load_security_config(str(sec_path)).error is None
    assert security.verify_password("anything", path=str(sec_path)) == (False, None)


def test_malformed_pending_config_is_reported(tmp_path) -> None:
    sec_path = tmp_path / "security.json"
    pending_path = tmp_path / "security.json.pending"
    pending_path.write_text('{"version": 1}', encoding="utf-8")

    res = security.load_pending_security_config(str(sec_path))
    assert res.error is not None


def test_encrypted_csv_settings_ai_config_and_backups(tmp_path, monkeypatch) -> None:
    sec_path = str(tmp_path / "security.json")
    _, key = security.setup_password("pass-1234", encrypt_at_rest=True, path=sec_path)
    assert key is not None

    # Encrypted CSV
    csv_path = str(tmp_path / "autosave.csv")
    df = pd.DataFrame(
        [
            {
                "Date": "2026-03-01",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Card",
                "Transfer To": "",
                "Amount": 42.5,
                "Description": "Secret Bakery",
            }
        ]
    )
    security.write_protected_bytes(csv_path, df.to_csv(index=False).encode("utf-8"), key)
    raw_disk = (tmp_path / "autosave.csv").read_bytes()
    assert raw_disk.startswith(security.ENCRYPTED_HEADER)
    assert b"Secret Bakery" not in raw_disk

    with pytest.raises(PermissionError):
        models.read_csv_robust(csv_path)

    loaded_df = models.read_csv_robust(csv_path, cipher_key=key)
    assert len(loaded_df) == 1
    assert loaded_df.loc[0, "Description"] == "Secret Bakery"

    # Encrypted settings
    settings_path = str(tmp_path / "settings.json")
    models.save_settings(models.AppSettings(savings_goal=9876.0), path=settings_path, cipher_key=key)
    assert b"9876" not in (tmp_path / "settings.json").read_bytes()
    loaded_settings = models.load_settings_with_report(path=settings_path, cipher_key=key)
    assert loaded_settings.error is None
    assert loaded_settings.settings.savings_goal == 9876.0

    # Encrypted AI config with session key
    ai_path = str(tmp_path / "ai_config.json")
    monkeypatch.setattr(ai_features, "CONFIG_PATH", ai_path)
    ai_features.set_session_key(key)
    try:
        ai_features.save_ai_config("AIzaSecretKey123456789", ai_features.DEFAULT_MODEL)
        assert b"AIzaSecretKey123456789" not in (tmp_path / "ai_config.json").read_bytes()
        assert ai_features.load_ai_config()["api_key"] == "AIzaSecretKey123456789"
        online, _ = ai_features.get_ai_status()
        assert online is True
    finally:
        ai_features.set_session_key(None)

    # Encrypted backup
    backup_dir = str(tmp_path / "backups")
    backup_path = models.create_backup_from_dataframe(
        df, label="manual", backup_dir=backup_dir, cipher_key=key
    )
    with open(backup_path, "rb") as fh:
        assert b"Secret Bakery" not in fh.read()
    restored = models.read_csv_robust(backup_path, cipher_key=key)
    assert restored.loc[0, "Description"] == "Secret Bakery"


def test_login_dialog_and_security_dialog(tmp_path) -> None:
    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    sec_path = str(tmp_path / "security.json")
    _, key = security.setup_password("pass-9999", encrypt_at_rest=True, path=sec_path)

    login = dialogs.LoginDialog(
        None, verify_fn=lambda pw: security.verify_password(pw, path=sec_path)
    )
    login.password_input.setText("wrong")
    login._attempt_unlock()
    assert login.result() != QDialog.DialogCode.Accepted
    assert not login.error_label.isHidden()

    login.password_input.setText("pass-9999")
    login._attempt_unlock()
    assert login.result() == QDialog.DialogCode.Accepted
    assert login.cipher_key == key
    login.close()

    sec_dlg = dialogs.SecurityDialog(
        None,
        lock_enabled=True,
        encrypt_at_rest=True,
        verify_fn=lambda pw: security.verify_password(pw, path=sec_path),
    )
    sec_dlg.current_input.setText("pass-9999")
    sec_dlg.new_input.setText("new-pass-11")
    sec_dlg.confirm_input.setText("new-pass-11")
    sec_dlg._on_save()
    assert sec_dlg.result() == QDialog.DialogCode.Accepted
    assert sec_dlg.values()["action"] == "change"
    sec_dlg.close()


def test_app_startup_lock_and_rekey_round_trip(tmp_path, monkeypatch) -> None:
    autosave_file = tmp_path / "autosave.csv"
    settings_file = tmp_path / "settings.json"
    ai_file = tmp_path / "ai_config.json"
    backup_dir = tmp_path / "backups"

    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(app_module, "BACKUP_DIR", str(backup_dir))
    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(models, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(ai_file))
    monkeypatch.setattr(app_module.FinanceApp, "check_for_updates_async", lambda self: None)
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
    )

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None

    # 1. Start without lock, add data, then enable App Lock + encryption
    window = app_module.FinanceApp()
    try:
        assert not window._startup_cancelled
        window.amount_input.setText("88.00")
        window.desc_input.setText("Encrypted Dinner")
        window.add_transaction()
        window.save_now()
        assert b"Encrypted Dinner" in autosave_file.read_bytes()

        class _EnableStub:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def exec(self) -> int:
                return QDialog.DialogCode.Accepted

            def values(self) -> dict:
                return {
                    "action": "enable",
                    "current_password": "",
                    "new_password": "vault-pin-1",
                    "encrypt_at_rest": True,
                }

        monkeypatch.setattr(app_module, "SecurityDialog", _EnableStub)
        window.open_security_settings()
        assert security.is_lock_enabled()
        assert autosave_file.read_bytes().startswith(security.ENCRYPTED_HEADER)
        assert b"Encrypted Dinner" not in autosave_file.read_bytes()
        assert settings_file.read_bytes().startswith(security.ENCRYPTED_HEADER)
    finally:
        window.close()

    # 2. Startup cancelled when lock dialog is rejected
    class _CancelLoginStub:
        def __init__(self, *args, **kwargs) -> None:
            self.cipher_key = None

        def exec(self) -> int:
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(app_module, "LoginDialog", _CancelLoginStub)
    cancelled_window = app_module.FinanceApp()
    assert cancelled_window._startup_cancelled is True
    cancelled_window.close()

    # 3. Startup succeeds with correct password and decrypts data
    class _ValidLoginStub:
        def __init__(self, *args, **kwargs) -> None:
            _, self.cipher_key = security.verify_password("vault-pin-1")

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr(app_module, "LoginDialog", _ValidLoginStub)
    unlocked = app_module.FinanceApp()
    try:
        assert not unlocked._startup_cancelled
        assert len(unlocked.df) == 1
        assert unlocked.df.loc[0, "Description"] == "Encrypted Dinner"
        assert json.loads(
            security.read_protected_bytes(str(settings_file), unlocked._cipher_key).decode("utf-8")
        )["savings_goal"] == unlocked.savings_goal
    finally:
        unlocked.close()


_QT_APP = None


def _prepare_app_paths(monkeypatch, tmp_path):
    global _QT_APP
    autosave_file = tmp_path / "autosave.csv"
    settings_file = tmp_path / "settings.json"
    ai_file = tmp_path / "ai_config.json"
    backup_dir = tmp_path / "backups"
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(app_module, "BACKUP_DIR", str(backup_dir))
    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(models, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(ai_file))
    monkeypatch.setattr(
        app_module.FinanceApp, "check_for_updates_async", lambda self: None
    )
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox,
            name,
            lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
        )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    _QT_APP = QApplication.instance() or QApplication([])
    return autosave_file, settings_file, ai_file, backup_dir


def _security_stub(action: str, password: str = "", encrypt: bool = True):
    class _Stub:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

        def values(self) -> dict:
            return {
                "action": action,
                "current_password": password,
                "new_password": password,
                "encrypt_at_rest": encrypt,
            }

    return _Stub


def _add_ledger_entry(window, autosave_file, description: str) -> None:
    window.amount_input.setText("12.50")
    window.desc_input.setText(description)
    window.add_transaction()
    window.save_now()
    assert description.encode("utf-8") in autosave_file.read_bytes()


def _recovery_login(password: str):
    """Login dialog stub that enters ``password`` through the recovery verifier."""

    class _RecoveryLogin:
        error: str = ""

        def __init__(self, *args, **kwargs) -> None:
            self.cipher_key = None
            verify_fn = kwargs.get("verify_fn")
            if verify_fn is not None:
                ok, self.cipher_key = verify_fn(password)
                assert ok is True

        def exec(self) -> int:
            return QDialog.DialogCode.Accepted

    return _RecoveryLogin


def _recovery_login_error(password: str):
    """Login stub that records the verifier's guidance without accepting."""

    class _RecoveryLogin:
        error: str = ""

        def __init__(self, *args, **kwargs) -> None:
            self.cipher_key = None
            verify_fn = kwargs.get("verify_fn")
            if verify_fn is not None:
                try:
                    verify_fn(password)
                except ValueError as exc:
                    type(self).error = str(exc)

        def exec(self) -> int:
            return QDialog.DialogCode.Rejected

    return _RecoveryLogin


def _prepare_interrupted_change(
    tmp_path, autosave_file, settings_file, ledger_key: str = "new"
) -> tuple[str, bytes, bytes]:
    """Create a half-finished password change with a pending journal."""
    sec_path = str(tmp_path / "security.json")
    _old_cfg, old_key = security.setup_password(
        "old-pass-11", encrypt_at_rest=True, path=sec_path
    )
    new_cfg, new_key = security.build_password_config(
        "new-pass-22", encrypt_at_rest=True
    )
    journal = dict(new_cfg)
    journal["wrapped_old_key"] = security.wrap_key(old_key, new_key)
    security.write_pending_security_config(journal, sec_path)

    frame = pd.DataFrame(
        [
            {
                "Date": "2026-03-01",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Card",
                "Transfer To": "",
                "Amount": 19.0,
                "Description": "Interrupted Dinner",
            }
        ]
    )
    ledger_cipher_key = new_key if ledger_key == "new" else old_key
    security.write_protected_bytes(
        str(autosave_file),
        frame.to_csv(index=False).encode("utf-8"),
        ledger_cipher_key,
    )
    models.save_settings(
        models.AppSettings(savings_goal=4321.0),
        path=str(settings_file),
        cipher_key=old_key,
    )
    return sec_path, old_key, new_key


def test_change_password_rekeys_ledger_and_clears_journal(tmp_path, monkeypatch) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Rekey me")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        old_key = window._cipher_key
        assert old_key is not None

        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("change", "second-pass-2")
        )
        window.open_security_settings()

        ok, new_key = security.verify_password("second-pass-2", path=sec_path)
        assert ok is True
        assert new_key is not None and new_key != old_key
        assert security.verify_password("first-pass-1", path=sec_path)[0] is False
        assert not os.path.exists(
            security.pending_security_config_path(sec_path)
        )
        assert b"Rekey me" in security.read_protected_bytes(
            str(autosave_file), new_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=new_key
        )
        assert settings.error is None
    finally:
        window.close()


def test_disable_failure_keeps_lock_and_encrypted_ledger(tmp_path, monkeypatch) -> None:
    autosave_file, _, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Still encrypted")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        old_key = window._cipher_key
        assert old_key is not None

        original_write = app_module.write_protected_bytes

        def failing_plain_write(path, plaintext, fernet_key=None):
            if (
                os.path.abspath(path) == os.path.abspath(str(autosave_file))
                and fernet_key is None
            ):
                raise OSError("simulated disable write failure")
            return original_write(path, plaintext, fernet_key)

        monkeypatch.setattr(app_module, "write_protected_bytes", failing_plain_write)
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("disable", "first-pass-1")
        )
        window.open_security_settings()

        assert security.is_lock_enabled(sec_path) is True
        assert security.verify_password("first-pass-1", path=sec_path)[0] is True
        raw = autosave_file.read_bytes()
        assert raw.startswith(security.ENCRYPTED_HEADER)
        assert b"Still encrypted" not in raw
        assert b"Still encrypted" in security.read_protected_bytes(
            str(autosave_file), old_key
        )
    finally:
        window.close()


def test_disable_app_lock_decrypts_ledger_and_settings(tmp_path, monkeypatch) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Disable me")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        assert security.is_lock_enabled(sec_path) is True
        assert autosave_file.read_bytes().startswith(security.ENCRYPTED_HEADER)

        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("disable", "first-pass-1")
        )
        window.open_security_settings()

        assert security.is_lock_enabled(sec_path) is False
        assert window._cipher_key is None
        raw = autosave_file.read_bytes()
        assert not raw.startswith(security.ENCRYPTED_HEADER)
        assert b"Disable me" in raw
        settings = json.loads(settings_file.read_text(encoding="utf-8"))
        assert settings["savings_goal"] == window.savings_goal
    finally:
        window.close()

    restarted = app_module.FinanceApp()
    try:
        assert not restarted._startup_cancelled
        assert "Disable me" in restarted.df["Description"].tolist()
    finally:
        restarted.close()


def test_commit_failure_rolls_back_to_the_old_key(tmp_path, monkeypatch) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Rollback me")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        old_key = window._cipher_key
        assert old_key is not None
        old_config = json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))

        def failing_commit(config, path=None):
            raise OSError("simulated security.json commit failure")

        monkeypatch.setattr(app_module, "write_security_config", failing_commit)
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("change", "second-pass-2")
        )
        window.open_security_settings()

        assert (
            json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))
            == old_config
        )
        assert security.verify_password("first-pass-1", path=sec_path)[0] is True
        assert security.verify_password("second-pass-2", path=sec_path)[0] is False
        assert b"Rollback me" in security.read_protected_bytes(
            str(autosave_file), old_key
        )
        assert not os.path.exists(security.pending_security_config_path(sec_path))
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=old_key
        )
        assert settings.error is None
    finally:
        window.close()


def test_interrupted_change_is_completed_at_startup(tmp_path, monkeypatch) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, _old_key, new_key = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file
    )

    monkeypatch.setattr(
        app_module, "LoginDialog", _recovery_login("new-pass-22")
    )
    window = app_module.FinanceApp()
    try:
        assert not window._startup_cancelled
        assert len(window.df) == 1
        assert window.df.loc[0, "Description"] == "Interrupted Dinner"
        assert window.savings_goal == 4321.0
        ok, active_key = security.verify_password("new-pass-22", path=sec_path)
        assert ok is True and active_key == new_key
        assert security.verify_password("old-pass-11", path=sec_path)[0] is False
        assert not os.path.exists(security.pending_security_config_path(sec_path))
        assert b"Interrupted Dinner" in security.read_protected_bytes(
            str(autosave_file), new_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=new_key
        )
        assert settings.error is None
        assert settings.settings.savings_goal == 4321.0
    finally:
        window.close()


def test_interrupted_change_aborts_if_rekey_fails(tmp_path, monkeypatch) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, old_key, new_key = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file
    )
    old_config = json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(app_module, "LoginDialog", _recovery_login("new-pass-22"))

    original_write = app_module.write_protected_bytes

    def failing_write(path, plaintext, fernet_key=None):
        if (
            os.path.abspath(path) == os.path.abspath(str(settings_file))
            and fernet_key is not None
        ):
            raise OSError("simulated re-key failure")
        return original_write(path, plaintext, fernet_key)

    monkeypatch.setattr(app_module, "write_protected_bytes", failing_write)
    blocked = app_module.FinanceApp()
    try:
        # The pending change must not be committed while a protected file still
        # uses the old key, or that file would become unreadable.
        assert blocked._startup_cancelled is True
        assert (
            json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))
            == old_config
        )
        assert security.verify_password("old-pass-11", path=sec_path)[0] is True
        assert os.path.exists(security.pending_security_config_path(sec_path))
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=old_key
        )
        assert settings.error is None
        assert b"Interrupted Dinner" in security.read_protected_bytes(
            str(autosave_file), new_key
        )
    finally:
        blocked.close()

    monkeypatch.setattr(app_module, "write_protected_bytes", original_write)
    recovered = app_module.FinanceApp()
    try:
        assert not recovered._startup_cancelled
        assert recovered.savings_goal == 4321.0
        ok, active_key = security.verify_password("new-pass-22", path=sec_path)
        assert ok is True and active_key == new_key
        assert not os.path.exists(security.pending_security_config_path(sec_path))
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=new_key
        )
        assert settings.error is None
        assert settings.settings.savings_goal == 4321.0
    finally:
        recovered.close()


def test_interrupted_change_before_ledger_write_accepts_old_password(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, old_key, new_key = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file, ledger_key="old"
    )
    monkeypatch.setattr(app_module, "LoginDialog", _recovery_login("old-pass-11"))

    window = app_module.FinanceApp()
    try:
        assert not window._startup_cancelled
        assert len(window.df) == 1
        assert window.df.loc[0, "Description"] == "Interrupted Dinner"
        assert not os.path.exists(
            security.pending_security_config_path(sec_path)
        )
        assert security.verify_password("old-pass-11", path=sec_path)[0] is True
        assert security.verify_password("new-pass-22", path=sec_path)[0] is False
        assert b"Interrupted Dinner" in security.read_protected_bytes(
            str(autosave_file), old_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=old_key
        )
        assert settings.error is None
        assert new_key != old_key
    finally:
        window.close()


def test_recovery_rejects_old_password_when_ledger_uses_new_key(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, _, _ = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file
    )
    login_stub = _recovery_login_error("old-pass-11")
    monkeypatch.setattr(app_module, "LoginDialog", login_stub)

    window = app_module.FinanceApp()
    try:
        assert window._startup_cancelled is True
        assert "previous password" in login_stub.error
        assert "new password" in login_stub.error
        assert os.path.exists(security.pending_security_config_path(sec_path))
    finally:
        window.close()


def test_recovery_rejects_new_password_before_the_ledger_moves(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, _, _ = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file, ledger_key="old"
    )
    login_stub = _recovery_login_error("new-pass-22")
    monkeypatch.setattr(app_module, "LoginDialog", login_stub)

    window = app_module.FinanceApp()
    try:
        assert window._startup_cancelled is True
        assert "That is the new password" in login_stub.error
        assert "previous password" in login_stub.error
        assert os.path.exists(security.pending_security_config_path(sec_path))
    finally:
        window.close()


def test_recovery_advice_reports_which_password_opens_the_ledger(
    tmp_path, monkeypatch
) -> None:
    autosave_file, _, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    window = app_module.FinanceApp.__new__(app_module.FinanceApp)
    _, old_key = security.build_password_config(
        "old-pass-11", encrypt_at_rest=True
    )
    _, new_key = security.build_password_config(
        "new-pass-22", encrypt_at_rest=True
    )
    _, other_key = security.build_password_config(
        "other-pass-33", encrypt_at_rest=True
    )
    payload = b"Date,Type,Amount\n2026-03-01,Expense,19.0\n"

    security.write_protected_bytes(str(autosave_file), payload, new_key)
    advice = window._security_recovery_advice(
        old_key, new_key, lock_enabled=True, has_journal=True
    )
    assert "Only the new password opens the ledger now" in advice

    security.write_protected_bytes(str(autosave_file), payload, old_key)
    advice = window._security_recovery_advice(
        old_key, new_key, lock_enabled=True, has_journal=True
    )
    assert "previous password still opens the ledger" in advice

    os.unlink(autosave_file)
    advice = window._security_recovery_advice(
        old_key, new_key, lock_enabled=True, has_journal=True
    )
    assert "ledger was not written" in advice
    assert "previous password" in advice

    security.write_protected_bytes(str(autosave_file), payload, other_key)
    advice = window._security_recovery_advice(
        old_key, new_key, lock_enabled=True, has_journal=True
    )
    assert "could not be opened with either password" in advice
    assert "previous password" not in advice.lower().replace(
        "either password", ""
    )


def test_failed_ledger_write_reports_that_the_old_password_still_works(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Keep my ledger")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        old_key = window._cipher_key
        assert old_key is not None

        messages: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, text, *args, **kwargs: (
                messages.append(str(text)) or QMessageBox.StandardButton.Ok
            ),
        )
        original_write = window._write_ledger_with_key

        def write_with_old_key_only(key):
            if key != old_key:
                raise OSError("simulated ledger write failure")
            return original_write(key)

        monkeypatch.setattr(
            window, "_write_ledger_with_key", write_with_old_key_only
        )
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("change", "second-pass-2")
        )
        window.open_security_settings()

        assert messages
        failure = messages[-1]
        assert "previous password and files were kept" in failure
        assert "rollback was incomplete" not in failure
        assert "new password" not in failure.lower()
        assert security.verify_password("first-pass-1", path=sec_path)[0] is True
        assert not os.path.exists(
            security.pending_security_config_path(sec_path)
        )
        assert b"Keep my ledger" in security.read_protected_bytes(
            str(autosave_file), old_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=old_key
        )
        assert settings.error is None
    finally:
        window.close()


def test_incomplete_rollback_reports_the_new_password_when_ledger_moved(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    window = app_module.FinanceApp()
    try:
        _add_ledger_entry(window, autosave_file, "Moved ledger")
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("enable", "first-pass-1")
        )
        window.open_security_settings()
        old_key = window._cipher_key
        assert old_key is not None

        messages: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            lambda parent, title, text, *args, **kwargs: (
                messages.append(str(text)) or QMessageBox.StandardButton.Ok
            ),
        )

        def failing_commit(config, path=None):
            raise OSError("simulated security.json commit failure")

        monkeypatch.setattr(app_module, "write_security_config", failing_commit)
        original_write = window._write_ledger_with_key

        def fail_when_restoring_old_key(key):
            if key == old_key:
                raise OSError("simulated rollback failure")
            return original_write(key)

        monkeypatch.setattr(
            window, "_write_ledger_with_key", fail_when_restoring_old_key
        )
        monkeypatch.setattr(
            app_module, "SecurityDialog", _security_stub("change", "second-pass-2")
        )
        window.open_security_settings()

        assert messages
        failure = messages[-1]
        assert "Only the new password opens the ledger now" in failure
        assert "new password you were setting" in failure
        pending_path = security.pending_security_config_path(sec_path)
        assert os.path.exists(pending_path)
        pending_ok, pending_key = security.verify_password(
            "second-pass-2", path=pending_path
        )
        assert pending_ok is True
        assert pending_key is not None
        assert b"Moved ledger" in security.read_protected_bytes(
            str(autosave_file), pending_key
        )
        assert security.verify_password("first-pass-1", path=sec_path)[0] is True
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=old_key
        )
        assert settings.error is None

        monkeypatch.setattr(window, "_write_ledger_with_key", original_write)
    finally:
        window.close()


def test_interrupted_change_aborts_if_ledger_cannot_be_rekeyed(
    tmp_path, monkeypatch
) -> None:
    autosave_file, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path, old_key, new_key = _prepare_interrupted_change(
        tmp_path, autosave_file, settings_file, ledger_key="old"
    )
    # Move only settings.json so the new password can authenticate recovery,
    # while the ledger still needs the missing step.
    models.save_settings(
        models.AppSettings(savings_goal=4321.0),
        path=str(settings_file),
        cipher_key=new_key,
    )
    old_config = json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(app_module, "LoginDialog", _recovery_login("new-pass-22"))

    original_write = app_module.write_protected_bytes

    def failing_ledger_write(path, plaintext, fernet_key=None):
        if (
            os.path.abspath(path) == os.path.abspath(str(autosave_file))
            and fernet_key == new_key
        ):
            raise OSError("simulated ledger re-key failure")
        return original_write(path, plaintext, fernet_key)

    monkeypatch.setattr(app_module, "write_protected_bytes", failing_ledger_write)
    blocked = app_module.FinanceApp()
    try:
        # security.json must not be committed while the ledger is still on the
        # previous key and cannot be moved.
        assert blocked._startup_cancelled is True
        assert (
            json.loads((tmp_path / "security.json").read_text(encoding="utf-8"))
            == old_config
        )
        assert security.verify_password("old-pass-11", path=sec_path)[0] is True
        assert os.path.exists(security.pending_security_config_path(sec_path))
        assert b"Interrupted Dinner" in security.read_protected_bytes(
            str(autosave_file), old_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=new_key
        )
        assert settings.error is None
    finally:
        blocked.close()

    # The previous password still opens the ledger, but not settings.json.
    # The verifier must point at the new password instead of clearing the
    # journal and leaving the new-key settings unreadable.
    old_login = _recovery_login_error("old-pass-11")
    monkeypatch.setattr(app_module, "LoginDialog", old_login)
    old_window = app_module.FinanceApp()
    try:
        assert old_window._startup_cancelled is True
        assert "protected files could not be opened" in old_login.error
        assert "new password" in old_login.error
        assert os.path.exists(security.pending_security_config_path(sec_path))
    finally:
        old_window.close()

    monkeypatch.setattr(app_module, "write_protected_bytes", original_write)
    monkeypatch.setattr(app_module, "LoginDialog", _recovery_login("new-pass-22"))
    recovered = app_module.FinanceApp()
    try:
        assert not recovered._startup_cancelled
        assert recovered.savings_goal == 4321.0
        ok, active_key = security.verify_password("new-pass-22", path=sec_path)
        assert ok is True and active_key == new_key
        assert not os.path.exists(security.pending_security_config_path(sec_path))
        assert b"Interrupted Dinner" in security.read_protected_bytes(
            str(autosave_file), new_key
        )
        settings = models.load_settings_with_report(
            path=str(settings_file), cipher_key=new_key
        )
        assert settings.error is None
        assert settings.settings.savings_goal == 4321.0
    finally:
        recovered.close()


def test_short_legacy_pin_sets_the_upgrade_prompt(
    tmp_path, monkeypatch
) -> None:
    _, _, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    sec_path = str(tmp_path / "security.json")
    monkeypatch.setattr(security, "MIN_PASSWORD_LENGTH", 1)
    security.setup_password("123", encrypt_at_rest=False, path=sec_path)
    monkeypatch.setattr(app_module, "LoginDialog", _recovery_login("123"))
    monkeypatch.setattr(
        app_module.FinanceApp, "_maybe_offer_app_lock_upgrade", lambda self: None
    )

    window = app_module.FinanceApp()
    try:
        assert not window._startup_cancelled
        assert window.settings.app_lock_upgrade_prompted is False
        assert window._kdf_upgrade_available is True
    finally:
        window.close()


def test_app_lock_upgrade_prompt_is_remembered_and_opens_settings(
    tmp_path, monkeypatch
) -> None:
    _, settings_file, _, _ = _prepare_app_paths(monkeypatch, tmp_path)
    window = app_module.FinanceApp()
    try:
        window._kdf_upgrade_available = True
        window.settings.app_lock_upgrade_prompted = False
        prompts: list[str] = []

        def decline(*args, **kwargs):
            prompts.append(str(args[2]))
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", decline)
        window._maybe_offer_app_lock_upgrade()

        assert len(prompts) == 1
        assert "older, weaker" in prompts[0]
        assert window.settings.app_lock_upgrade_prompted is True
        loaded = models.load_settings_with_report(path=str(settings_file))
        assert loaded.error is None
        assert loaded.settings.app_lock_upgrade_prompted is True

        window._maybe_offer_app_lock_upgrade()
        assert len(prompts) == 1

        opened: list[bool] = []
        window.settings.app_lock_upgrade_prompted = False
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
        )
        monkeypatch.setattr(
            window, "open_security_settings", lambda: opened.append(True)
        )
        window._maybe_offer_app_lock_upgrade()

        assert opened == [True]
        assert window.settings.app_lock_upgrade_prompted is False
    finally:
        window.close()
