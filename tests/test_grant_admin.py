"""Pins the grant-admin script (#33): it makes an already registered user an admin by email, matched the way
login matches it, and exits non-zero with a clear message for an email no user has, changing nothing.

Drives `scripts.grant_admin.main` with the shared DB fake and the MySQL user lookup faked.
"""
from types import SimpleNamespace

import pytest

import scripts.grant_admin as grant_admin
from tests.graph.fakes import FakeDb


class RecordingDb(FakeDb):
    commits = 0

    async def commit(self):
        RecordingDb.commits += 1


@pytest.fixture
def users(monkeypatch):
    users = {"ada@example.com": SimpleNamespace(email="ada@example.com", role="user")}

    async def get_user_by_email(db, email):
        return users.get(email.strip().lower())

    RecordingDb.commits = 0
    monkeypatch.setattr(grant_admin, "get_user_by_email", get_user_by_email)
    monkeypatch.setattr(grant_admin, "AsyncSessionLocal", RecordingDb)
    return users


def test_a_registered_user_becomes_an_admin_by_email(users, capsys):
    grant_admin.main(["  Ada@Example.com "])

    assert users["ada@example.com"].role == "admin"
    assert RecordingDb.commits == 1
    assert "ada@example.com is now an admin" in capsys.readouterr().out


def test_an_unknown_email_exits_non_zero_with_a_clear_message_and_changes_nothing(users, capsys):
    with pytest.raises(SystemExit) as exit_:
        grant_admin.main(["nobody@example.com"])

    assert exit_.value.code != 0
    assert "No registered user has the email nobody@example.com" in capsys.readouterr().err
    assert users["ada@example.com"].role == "user"
    assert RecordingDb.commits == 0
