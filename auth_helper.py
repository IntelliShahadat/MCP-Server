# auth_helper.py

import os
from fastapi import Header, HTTPException
from jose import jwt, JWTError
from dotenv import load_dotenv

from log_utils import log_event

load_dotenv()

# IMPORTANT: this must be the SAME secret/algorithm as api_server/.env
# so tokens issued by the API server are valid here too.
SECRET_KEY = os.getenv("JWT_SECRET_KEY", "insecure-dev-secret-change-me")
ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")


def get_caller( authorization: str = Header(...), x_session_id: str = Header(None, alias="X-Session-Id"),) -> dict:

    """
    Extracts and validates the JWT from the Authorization header.
    Returns {"token": raw_token, "employee_id": int, "role": str}.
    """

    if not authorization.startswith("Bearer "):
        log_event(x_session_id, "auth_helper.py", "get_caller", "Missing bearer token", level="ERROR")
        raise HTTPException(status_code=401, detail="Missing bearer token")

    token = authorization.split(" ", 1)[1]
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        log_event(x_session_id, "auth_helper.py", "get_caller", "JWT decode failed", level="ERROR")
        raise HTTPException(status_code=401, detail="Invalid or expired token")


    log_event(x_session_id, "auth_helper.py", "get_caller", f"Validated token for employee_id={payload['sub']}")
    return {"token": token, "employee_id": int(payload["sub"]), "role": payload["role"]}


def require_hr_caller(caller: dict) -> None:
    if caller["role"] not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR access required")
