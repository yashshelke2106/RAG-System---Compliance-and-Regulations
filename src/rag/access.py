"""Role-based access control (RBAC) at the document level.

Design choices that matter in a compliance setting:

* **Filter before retrieval, not after generation.** Restricted chunks are removed
  from the candidate pool before fusion/reranking, so they can never reach the
  prompt, the citations, or the refusal-score calculation.
* **No existence leaks.** A user asking about a document they cannot see gets the
  same refusal as for an out-of-corpus question; the response never says
  "you are not allowed to see this".
* **Two credential types.** Humans authenticate with a JWT bearer token whose
  `roles` claim comes from the identity provider; services use API keys.
* **Keys are stored hashed.** config/users.json maps sha256(api_key) -> user, so
  the file can be committed for demos without committing usable secrets in
  production (rotate the demo keys before any real deployment).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .config import settings
from .schemas import Chunk

ADMIN_ROLE = "admin"


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str]

    @property
    def is_admin(self) -> bool:
        return ADMIN_ROLE in self.roles


# Used by the CLI / eval when no auth is involved: sees everything.
SYSTEM = Principal(user_id="system", roles=frozenset({ADMIN_ROLE}))


def can_access(principal: Principal | None, chunk: Chunk) -> bool:
    if principal is None:
        return False  # deny by default
    if principal.is_admin:
        return True
    allowed = getattr(chunk, "allowed_roles", ("*",))  # tolerate old pickled indexes
    return "*" in allowed or bool(principal.roles.intersection(allowed))


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class UserDirectory:
    """API-key -> Principal lookup, backed by a JSON file of hashed keys."""

    def __init__(self, users: dict[str, dict]) -> None:
        self._by_hash = users

    @classmethod
    def load(cls, path: Path | None = None) -> UserDirectory:
        path = Path(path) if path else settings.users_file
        if not path.exists():
            return cls({})
        return cls(json.loads(path.read_text(encoding="utf-8")).get("users", {}))

    def authenticate(self, api_key: str | None) -> Principal | None:
        if not api_key:
            return None
        rec = self._by_hash.get(hash_key(api_key))
        if not rec:
            return None
        if rec.get("demo") and settings.is_prod:
            return None  # published demo keys never work in prod
        return Principal(user_id=rec["user_id"], roles=frozenset(rec.get("roles", [])))


class TokenError(ValueError):
    pass


def principal_from_jwt(token: str) -> Principal:
    """Validate a bearer token (signature, exp, aud, optional iss) and map its
    `sub` and `roles` claims to a Principal. Raises TokenError on any failure."""
    import jwt

    if not settings.jwt_secret:
        raise TokenError("JWT auth not configured")
    try:
        claims = jwt.decode(
            token, settings.jwt_secret, algorithms=[settings.jwt_algorithm],
            audience=settings.jwt_audience, issuer=settings.jwt_issuer or None,
            options={"require": ["exp", "sub"]},
        )
    except jwt.PyJWTError as e:
        raise TokenError(str(e)) from e
    roles = claims.get("roles", [])
    if isinstance(roles, str):
        roles = roles.split()
    return Principal(user_id=str(claims["sub"]), roles=frozenset(map(str, roles)))


def mint_jwt(sub: str, roles: list[str], ttl_s: int = 3600) -> str:
    """Dev helper (cli `token`). In production, tokens come from your IdP."""
    import time

    import jwt

    now = int(time.time())
    claims = {"sub": sub, "roles": roles, "aud": settings.jwt_audience, "iat": now, "exp": now + ttl_s}
    if settings.jwt_issuer:
        claims["iss"] = settings.jwt_issuer
    return jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def load_acl(path: Path | None = None) -> dict[str, list[str]]:
    """doc_id -> allowed roles. Documents not listed fall back to the "default" entry
    (or "*" if none). Example: {"default": ["*"], "AML-Policy.pdf": ["aml_analyst"]}"""
    path = Path(path) if path else settings.acl_file
    if not path.exists():
        return {"default": ["*"]}
    return json.loads(path.read_text(encoding="utf-8")).get("documents", {"default": ["*"]})


def roles_for_doc(doc_id: str, acl: dict[str, list[str]]) -> tuple[str, ...]:
    return tuple(acl.get(doc_id, acl.get("default", ["*"])))
