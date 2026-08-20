# log_utils.py
"""
The MCP server doesn't own the logs/ folder - the API server does. So every
log call here is a small HTTP POST to the API server's /logs endpoint.

Fire-and-forget by design: if logging fails (API server briefly down,
network hiccup), it must NEVER break the actual chat request. Every call is
wrapped in try/except and swallows errors silently (optionally printing a
one-line warning to the console for local debugging).
"""
import os
import httpx
from dotenv import load_dotenv
import sys


load_dotenv()

API_SERVER_URL = os.getenv("API_SERVER_URL", "http://127.0.0.1:8000")
_client = httpx.Client(timeout = 2.0)

def log_event(
    session_id: str | None,
    script: str,
    method: str,
    message: str,
    level: str = "INFO",
):
    if not session_id:
        session_id = "unscoped"
    try:
        _client.post(
            f"{API_SERVER_URL}/logs",
            json={
                "session_id": session_id,
                "source": "mcp_server",
                "script": script,
                "method": method,
                "message": message,
                "level": level,
            },
        )
    except Exception as e:
        print(f"[log_utils] Failed to send log entry: {e}",file = sys.stderr)
