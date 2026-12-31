import secrets
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import APIKeyHeader

from app.config import Settings, get_settings

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(
    api_key: Annotated[str | None, Depends(api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    configured = settings.gateway_api_keys.get_secret_value().split(",")
    valid = [key.strip() for key in configured if key.strip()]
    supplied = (api_key or "").encode()
    if not any(secrets.compare_digest(supplied, key.encode()) for key in valid):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return api_key
