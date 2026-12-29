"""Make an already registered user an admin, by email (#33). Only an admin can start a Fetch Run by hand.

    uv run python -m scripts.grant_admin someone@example.com

Exits non-zero, changing nothing, when no registered user has that email. The role takes effect on the user's
next request: the bearer token carries only the user id, and `require_admin` reads the role from MySQL.
"""
import argparse
import asyncio
import sys

from db.crud import get_user_by_email
from db.session import AsyncSessionLocal


async def grant_admin(email: str) -> bool:
    """Set the role of the user with this email to "admin"; False when there is no such user."""
    async with AsyncSessionLocal() as db:
        user = await get_user_by_email(db, email)
        if user is None:
            return False
        user.role = "admin"
        await db.commit()
        return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("email", help="email the user registered with")
    email = parser.parse_args(argv).email.strip().lower()
    if not asyncio.run(grant_admin(email)):
        print(f"No registered user has the email {email}; register first, then run this again.", file=sys.stderr)
        sys.exit(1)
    print(f"{email} is now an admin")


if __name__ == "__main__":
    main()
