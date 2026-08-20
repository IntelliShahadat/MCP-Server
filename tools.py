# tools.py

"""
Tool functions callable by the AI. Every tool that touches employee data
forwards the caller's own JWT to the API server, so the API server's existing
authorization rules (an employee can only see their own data; HR can see
everyone's) are enforced in exactly one place - not duplicated here.

Every tool also forwards session_id as an X-Session-Id header when it
calls the API server, so that request's log lines land in the SAME log file
as the rest of this chat turn - even though the API server is a separate process.
"""
import os
import httpx
from dotenv import load_dotenv

from rag.retriever import search_hr_policies
from log_utils import log_event


load_dotenv()

API_SERVER_URL = os.getenv("API_SERVER_URL", "http://127.0.0.1:8000")


def _auth_headers(token: str, session_id: str | None) -> dict:
    headers = {"Authorization": f"Bearer {token}"}
    if session_id:
        headers["X-Session-Id"] = session_id
    return headers

def _to_int_or_none(value):
    """
    LLMs sometimes send placeholder words instead of real numbers (e.g.
    "current" instead of an actual month number) even when the tool schema
    says integer. Never trust this blindly - coerce cleanly or drop it,
    so a bad guess becomes 'use the default' instead of a 422 error.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None  # e.g. "current", "this year" - fall back to server default
    return None


def get_leave_balance(token: str, session_id: str | None = None, year: int | None = None) -> dict:
    log_event(session_id, "tools.py", "get_leave_balance", f"Calling API server, year={year}")
    params = {"year": year} if year else {}
    r = httpx.get(f"{API_SERVER_URL}/leave/balance", headers=_auth_headers(token, session_id), params=params)
    r.raise_for_status()
    return r.json()


def get_leave_requests(token: str, session_id: str | None = None, status: str | None = None) -> dict:
    log_event(session_id, "tools.py", "get_leave_requests", f"Calling API server, status={status}")
    params = {"status": status} if status else {}
    r = httpx.get(f"{API_SERVER_URL}/leave/requests", headers=_auth_headers(token, session_id), params=params)
    r.raise_for_status()
    return r.json()


def get_attendance_summary(token: str, session_id: str | None = None,employee_id: int| None = None, month: int | None = None, year: int | None = None) -> dict:
    month = _to_int_or_none(month)
    year = _to_int_or_none(year)
    log_event(session_id, "tools.py", "get_attendance_summary", f"Calling API server, month={month}, year={year}")

    params = {}
    if month:
        params["month"] = month
    if year:
        params["year"] = year
    if employee_id:
        params["employee_id"] = employee_id
    r = httpx.get(f"{API_SERVER_URL}/attendance/summary", headers=_auth_headers(token, session_id), params=params)
    if r.status_code == 403:
        return{"error":"Not authorized to view this employee's attendance."}
    r.raise_for_status()
    return r.json()


def get_upcoming_holidays(token: str, session_id: str | None = None) -> dict:
    log_event(session_id, "tools.py", "get_upcoming_holidays", "Calling API server")
    r = httpx.get(
        f"{API_SERVER_URL}/holidays", headers=_auth_headers(token, session_id), params={"upcoming_only": True}
    )
    r.raise_for_status()
    return {"holidays": r.json()}


def search_hr_policy(token: str, query: str, session_id: str | None = None) -> dict:
    log_event(session_id, "tools.py", "search_hr_policy", f"Searching vector DB for: {query!r}")
    hits = search_hr_policies(query)
    log_event(session_id, "tools.py", "search_hr_policy", f"Found {len(hits)} matching chunks")
    return {"results": hits}


def get_employee_info_for_hr(token: str, employee_id: int, session_id: str | None = None) -> dict:  # Call Point -> 26 (HTTP.Get Employee info)
    """HR-only tool: looks up another employee's profile. The API server itself
    enforces that only 'hr'/'admin' roles may call this endpoint with someone
    else's employee_id - if a regular employee's token is used, the API server
    returns 403 and this tool surfaces that as an error message to the LLM."""

    log_event(session_id, "tools.py", "get_employee_info_for_hr", f"Calling API server for employee_id={employee_id}")
    r = httpx.get(f"{API_SERVER_URL}/employees/{employee_id}", headers=_auth_headers(token, session_id))  # Call Point -> 27 (Requesting "api_server/auth.py.get_current_employee" to get employee info and waiting for response)
    if r.status_code == 403:
        return {"error": "Not authorized to view this employee's data."}
    r.raise_for_status()
    return r.json()


def get_team_leave_requests_for_hr(token: str, employee_id: int, session_id: str | None = None, status: str | None = None) -> dict:
    log_event(session_id, "tools.py", "get_team_leave_requests_for_hr", f"Calling API server for employee_id={employee_id}")
    params = {"employee_id": employee_id}
    if status:
        params["status"] = status
    r = httpx.get(f"{API_SERVER_URL}/leave/requests", headers=_auth_headers(token, session_id), params=params)
    if r.status_code == 403:
        return {"error": "Not authorized."}
    r.raise_for_status()
    return r.json()

def get_employee_attendance_for_hr(
        token: str,
        employee_id: int,
        session_id: str | None = None,
        month: int | None = None,
        year: int | None = None,
) -> dict:
    return get_attendance_summary(token=token,session_id=session_id,employee_id=employee_id,month=month,year=year)



def get_employee_leave_balance_for_hr(
    token: str,
    employee_id: int,
    session_id: str | None = None,
    year: int | None = None,
) -> dict:
    log_event(session_id, "tools.py", "get_employee_leave_balance_for_hr", f"Calling API server for employee_id={employee_id}, year={year}")
    params = {"employee_id": employee_id}
    if year:
        params["year"] = year
    r = httpx.get(f"{API_SERVER_URL}/leave/balance", headers=_auth_headers(token, session_id), params=params)
    if r.status_code == 403:
        return {"error": "Not authorized to view this employee's leave balance."}
    r.raise_for_status()
    return r.json()



# # ---------------------------------------------------------------
# # Tool schema (OpenAI/Ollama function-calling format).
# # Every employee gets the first 5 tools; HR additionally gets the last 2
# # (the agent decides which set to offer based on the caller's role - see agent.py)
# # ---------------------------------------------------------------
# EMPLOYEE_TOOLS = [
#     {
#         "type": "function",
#         "function": {
#             "name": "get_leave_balance",
#             "description": "Get the logged-in employee's leave balance (casual/sick/earned/unpaid) for a given year.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {"year": {"type": "integer", "description": "e.g. 2026"}},
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "get_leave_requests",
#             "description": "Get the logged-in employee's leave request history and their status (pending/approved/rejected).",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "status": {"type": "string", "enum": ["pending", "approved", "rejected"]}
#                 },
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "get_attendance_summary",
#             "description": "Get the logged-in employee's attendance summary (present/absent/half day counts) for a given month/year. Omit month/year entirely if the user means the current month - do not guess or pass placeholder text.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "month": {"type": "integer", "description": "1-12. Omit if asking about the current month."},
#                     "year": {"type": "integer", "description": "e.g. 2026.  Omit if asking about the current year."},
#                 },
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "get_upcoming_holidays",
#             "description": "Get the list of upcoming company holidays.",
#             "parameters": {"type": "object", "properties": {}},
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "search_hr_policy",
#             "description": "Search the company's HR policy documents (leave policy, code of conduct, benefits, etc.) to answer policy questions.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {"query": {"type": "string", "description": "The policy question to search for"}},
#                 "required": ["query"],
#             },
#         },
#     },
# ]

# HR_ONLY_TOOLS = [
#     {
#         "type": "function",
#         "function": {
#             "name": "get_employee_info_for_hr",
#             "description": "HR only: look up any employee's profile information by employee_id.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {"employee_id": {"type": "integer"}},
#                 "required": ["employee_id"],
#             },
#         },
#     },
#     {
#         "type": "function",
#         "function": {
#             "name": "get_team_leave_requests_for_hr",
#             "description": "HR only: get any employee's leave requests by employee_id, optionally filtered by status.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "employee_id": {"type": "integer"},
#                     "status": {"type": "string", "enum": ["pending", "approved", "rejected"]},
#                 },
#                 "required": ["employee_id"],
#             },
#         },
#     },

#     {
#         "type": "function",
#         "function":{
#             "name": "get_employee_attendance_for_hr",
#             "description": "Hr only: get any employee's attendance summary by employee_id, for a given month/year. Omit month/year for the current month.",
#             "parameters":{
#                 "type": "object",
#                 "properties": {
#                     "employee_id": {"type":"integer"},
#                     "month": {"type": "integer", "description": "1-12. Omit if asking about the current month."},
#                     "year": {"type": "integer", "description": "e.g. 2026. Omit if asking about the current year."},
#                 },
#                 "required":["employee_id"]
#             },

#         },

#     },

# ]

# TOOL_REGISTRY = { # Call Point -> 24 (List of methods to work as tools for MCP server. Suppose called for "get_employee_info_for_hr")
#     "get_leave_balance": get_leave_balance,
#     "get_leave_requests": get_leave_requests,
#     "get_attendance_summary": get_attendance_summary,
#     "get_upcoming_holidays": get_upcoming_holidays,
#     "search_hr_policy": search_hr_policy,
#     "get_employee_info_for_hr": get_employee_info_for_hr, # Call Point -> 25 (This method will execute now, since this tool is requested)
#     "get_team_leave_requests_for_hr": get_team_leave_requests_for_hr,
#     "get_employee_attendance_for_hr" : get_employee_attendance_for_hr,
# }
