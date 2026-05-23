"""Supabase JWT refresh-token auto-refresh for groundcheck.

Exchanges RECALL_REFRESH_TOKEN for a short-lived access token via the Supabase
auth REST API (uses SUPABASE_ANON_KEY — not the service key). Supabase rotates
the refresh token on each exchange, so the new token is written back to the env
for subsequent calls within the same process.
"""
import os

import httpx

_access_token: str | None = None
_user_id: str | None = None


async def _exchange(refresh_token: str) -> dict:
    url = os.environ["SUPABASE_URL"]
    anon_key = os.environ["SUPABASE_ANON_KEY"]
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(
            f"{url}/auth/v1/token",
            params={"grant_type": "refresh_token"},
            headers={"apikey": anon_key, "Content-Type": "application/json"},
            json={"refresh_token": refresh_token},
        )
        r.raise_for_status()
        return r.json()


async def get_access_token() -> str:
    global _access_token, _user_id
    if _access_token is None:
        data = await _exchange(os.environ["RECALL_REFRESH_TOKEN"])
        _access_token = data["access_token"]
        _user_id = data["user"]["id"]
        # Supabase rotates the refresh token — persist the new one in-process
        os.environ["RECALL_REFRESH_TOKEN"] = data["refresh_token"]
    return _access_token


async def get_user_id() -> str:
    global _user_id
    if _user_id is None:
        await get_access_token()
    return _user_id


async def invalidate() -> None:
    """Force a fresh token exchange on the next get_access_token() call."""
    global _access_token
    _access_token = None
