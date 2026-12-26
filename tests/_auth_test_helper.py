"""Shared test helper to provision real SQLite-validated Admin & Operator sessions in tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

from src.security import AuthService, Role
from src.storage import SQLiteTelemetryRepository


@dataclass
class TestAuthBundle:
    repo: SQLiteTelemetryRepository
    auth: AuthService
    admin_secret: str
    operator_secret: str
    _tmpdir: tempfile.TemporaryDirectory | None = None

    def close(self) -> None:
        self.repo.close()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()


def make_test_auth_bundle(
    repo: SQLiteTelemetryRepository | None = None,
) -> TestAuthBundle:
    tmpdir = None
    if repo is None:
        tmpdir = tempfile.TemporaryDirectory()
        repo = SQLiteTelemetryRepository(Path(tmpdir.name) / "test_auth.db")
        repo.initialize()

    auth = AuthService(repo)
    auth.bootstrap_initial_admin("test_admin", "AdminStrong!1234")
    adm_secret = auth.login("test_admin", "AdminStrong!1234").session_secret
    assert adm_secret is not None
    auth.create_user("test_op", "OperatorStrong!1", Role.OPERATOR, actor_session_secret=adm_secret)
    op_secret = auth.login("test_op", "OperatorStrong!1").session_secret
    assert op_secret is not None
    return TestAuthBundle(
        repo=repo,
        auth=auth,
        admin_secret=adm_secret,
        operator_secret=op_secret,
        _tmpdir=tmpdir,
    )


def attach_test_auth(at, *, role: str = "operator") -> TestAuthBundle:
    """Attach a real SQLite-backed AuthService and live session secret to a Streamlit AppTest."""
    bundle = make_test_auth_bundle()
    at.session_state["auth_service"] = bundle.auth
    if role == "admin":
        at.session_state["auth_session_secret"] = bundle.admin_secret
    elif role == "viewer":
        bundle.auth.create_user("test_viewer", "ViewerStrong!12", Role.VIEWER, actor_session_secret=bundle.admin_secret)
        v_sec = bundle.auth.login("test_viewer", "ViewerStrong!12").session_secret
        assert v_sec is not None
        at.session_state["auth_session_secret"] = v_sec
    else:
        at.session_state["auth_session_secret"] = bundle.operator_secret
    return bundle
