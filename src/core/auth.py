"""Verify Clerk session JWTs; authorization remains a database responsibility."""

from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt

from src.core.config import CONFIG

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True, slots=True)
class Principal:
    """A verified identity, with no client-controlled document permissions."""

    user_id: str


@lru_cache(maxsize=4)
def jwks_client(issuer: str):
    """Cache public signing keys; derive the JWKS target only from trusted config."""
    return jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json", cache_keys=True, lifespan=300, timeout=5)


def _decode_session(token: str, issuer: str) -> dict:
    """Verify the token against the configured issuer and signing key."""
    key = CONFIG.CLERK_JWT_KEY or jwks_client(issuer).get_signing_key_from_jwt(token).key
    return jwt.decode(
        token, key, algorithms=["RS256"], issuer=issuer,
        audience=CONFIG.CLERK_AUDIENCE,
        options={"verify_aud": bool(CONFIG.CLERK_AUDIENCE), "require": ["exp", "iat", "nbf", "iss", "sub", "sid"]},
        leeway=5,
    )


def current_principal(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Principal:
    """Check signature, lifetime, issuer and authorized frontend before serving data."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(401, "Sign in to continue", headers={"WWW-Authenticate": "Bearer"})
    issuer = CONFIG.CLERK_ISSUER.rstrip("/")
    parties = {p.strip() for p in CONFIG.CLERK_AUTHORIZED_PARTIES.split(",") if p.strip()}
    if urlsplit(issuer).scheme != "https" or not urlsplit(issuer).hostname or not parties:
        raise HTTPException(503, "Clerk authentication is not configured")
    try:
        claims = _decode_session(credentials.credentials, issuer)
        subject = claims["sub"]
        if not isinstance(subject, str) or not subject.startswith("user_") or len(subject) > 256:
            raise jwt.InvalidTokenError("Expected a user session")
        if not isinstance(claims["sid"], str) or not claims["sid"]:
            raise jwt.InvalidTokenError("Expected a session identifier")
        if claims.get("azp") not in parties or claims.get("sts") == "pending":
            raise jwt.InvalidTokenError("Session is not authorized for this frontend")
        return Principal(subject)
    except jwt.PyJWKClientConnectionError as exc:
        raise HTTPException(503, "Unable to verify the session right now") from exc
    except (jwt.PyJWTError, ValueError, TypeError) as exc:
        raise HTTPException(401, "Invalid or expired session", headers={"WWW-Authenticate": "Bearer"}) from exc
