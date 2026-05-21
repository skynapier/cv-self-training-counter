"""Label Studio API authentication."""
from __future__ import annotations

import sys

import requests


def get_auth_headers(base_url: str, token: str) -> dict[str, str]:
    """Get authorization headers. Handles both access tokens and refresh tokens.

    Tries the token directly first, then attempts to exchange it as a
    refresh token for an access token.
    """
    # Try as direct token
    r = requests.get(f"{base_url}/api/projects/", headers={"Authorization": f"Token {token}"})
    if r.status_code == 200:
        return {"Authorization": f"Token {token}"}

    # Try exchanging as refresh token -> access token
    r = requests.post(f"{base_url}/api/token/refresh", json={"refresh": token})
    if r.status_code == 200:
        access = r.json().get("access")
        if access:
            return {"Authorization": f"Bearer {access}"}

    raise RuntimeError(f"Cannot authenticate with Label Studio at {base_url}")
