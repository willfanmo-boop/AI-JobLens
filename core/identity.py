"""The Identity: whoever makes a request, a registered user (`user_id`) or an anonymous visitor (`anon_id`).

Kept free of imports from the app so every layer can use it: `api.deps` resolves it from the request headers,
and `db.crud`, which `api.deps` imports, builds one at runtime when it swaps in an Active Resume.
"""
from dataclasses import dataclass


@dataclass
class Identity:
    user_id: int | None
    anon_id: str | None
