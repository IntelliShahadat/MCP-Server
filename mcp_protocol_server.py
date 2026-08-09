"""
Real MCP protocol server exposing all HR tools via @mcp.tool().

Runs over stdio transport - spawned as a subprocess by server.py at startup
(see the lifespan handler there) and kept alive for the life of that process,
rather than restarted per chat request. agent.py talks to this file entirely
through the MCP protocol (list_tools / call_tool), never by importing it directly.

IMPORTANT: this process's stdout is the MCP protocol wire. Never print() to
stdout anywhere in this file or anything it imports (tools.py, log_utils.py) -
use stderr or the existing log_event() HTTP-based logging instead.
"""
from mcp.server.fastmcp import FastMCP
import tools as tool_impls

mcp = FastMCP("hr-chatbot-tools")


@mcp.tool()
def get_leave_balance(token: str, session_id: str = "", year: int | None = None) -> dict:
    """Get the logged-in employee's leave balance (casual/sick/earned/unpaid) for a given year. Requires their JWT token."""
    return tool_impls.get_leave_balance(token=token, session_id=session_id or None, year=year)


@mcp.tool()
def get_leave_requests(token: str, session_id: str = "", status: str | None = None) -> dict:
    """Get the logged-in employee's leave request history and status (pending/approved/rejected). Requires their JWT token."""
    return tool_impls.get_leave_requests(token=token, session_id=session_id or None, status=status)


@mcp.tool()
def get_attendance_summary(
    token: str,
    session_id: str = "",
    month: int | None = None,
    year: int | None = None,
) -> dict:
    """Get the logged-in employee's own attendance summary for a given month/year. Requires their JWT token."""
    return tool_impls.get_attendance_summary(token=token, session_id=session_id or None, month=month, year=year)


@mcp.tool()
def get_upcoming_holidays(token: str, session_id: str = "") -> dict:
    """Get the list of upcoming company holidays. Requires a valid JWT token."""
    return tool_impls.get_upcoming_holidays(token=token, session_id=session_id or None)


@mcp.tool()
def search_hr_policy(token: str, query: str, session_id: str = "") -> dict:
    """Search the company's HR policy documents (leave policy, code of conduct, benefits) to answer policy questions."""
    return tool_impls.search_hr_policy(token=token, query=query, session_id=session_id or None)


@mcp.tool()
def get_employee_info_for_hr(token: str, employee_id: int, session_id: str = "") -> dict:
    """HR only: look up any employee's profile information by employee_id."""
    return tool_impls.get_employee_info_for_hr(token=token, employee_id=employee_id, session_id=session_id or None)


@mcp.tool()
def get_team_leave_requests_for_hr(
    token: str,
    employee_id: int,
    session_id: str = "",
    status: str | None = None,
) -> dict:
    """HR only: get any employee's leave requests by employee_id, optionally filtered by status."""
    return tool_impls.get_team_leave_requests_for_hr(
        token=token, employee_id=employee_id, session_id=session_id or None, status=status
    )


@mcp.tool()
def get_employee_attendance_for_hr(
    token: str,
    employee_id: int,
    session_id: str = "",
    month: int | None = None,
    year: int | None = None,
) -> dict:
    """HR only: get any employee's attendance summary by employee_id, for a given month/year."""
    return tool_impls.get_employee_attendance_for_hr(
        token=token, employee_id=employee_id, session_id=session_id or None, month=month, year=year
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")