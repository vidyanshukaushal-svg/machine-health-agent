"""Interactive CLI to bootstrap the initial Administrator account (Phase 3C.1)."""

from __future__ import annotations

import argparse
import getpass
from pathlib import Path
import sys

from src.security.auth import AuthService
from src.storage import create_repository


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap initial Administrator account.")
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to SQLite historian/auth database (defaults to MHI_DB_PATH resolution).",
    )
    parser.add_argument("--username", required=True, help="Administrator username.")
    args = parser.parse_args(argv)

    repo = create_repository(explicit_db_path=args.db_path, initialize=True)
    try:
        auth = AuthService(repo)
        if auth.has_active_administrator():
            print("Bootstrap rejected: an active administrator already exists.", file=sys.stderr)
            return 1
        pw1 = getpass.getpass("Enter administrator password (min 12 chars): ")
        pw2 = getpass.getpass("Confirm administrator password: ")
        if pw1 != pw2:
            print("Passwords do not match.", file=sys.stderr)
            return 1
        user = auth.bootstrap_initial_admin(args.username, pw1)
        print(f"Bootstrapped initial administrator '{user.username}' (user_id={user.user_id}).")
        return 0
    finally:
        repo.close()


if __name__ == "__main__":
    raise SystemExit(main())
