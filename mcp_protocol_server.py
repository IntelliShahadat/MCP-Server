"""
Real MCP protocol server exposing all HR tools via @mcp.tool().

Runs over stdio transport - spawned as a subprocess by server.py at startup.
agent.py talks to this file entirely through the MCP protocol.

IMPORTANT: this process's stdout is the MCP protocol wire. Never print() to
stdout anywhere in this file or anything it imports.

TOOL SEARCH: uses the standalone `fastmcp` package's BM25SearchTransform
(NOT the mcp.server.fastmcp bundled in the official mcp SDK - a different,
more actively developed package with this feature). Once a server exposes
more than a handful of tools, sending every schema on every request wastes
tokens and measurably hurts tool-selection accuracy. BM25SearchTransform
solves this WITHOUT any LLM or embedding call: list_tools() now returns
just two synthetic tools (search_tools, call_tool) instead of the full
catalog; agent.py calls search_tools with the user's query, gets back a
BM25-ranked shortlist, and only THOSE tools get shown to the LLM as
options. Confirmed compatible with the official mcp package's
ClientSession/stdio_client (server.py's client) without any changes there.
"""
from typing import Annotated, Literal
from pydantic import Field
from fastmcp import FastMCP
from fastmcp.server.transforms.search import BM25SearchTransform
import tools as tool_impls

# max_results is intentionally generous (not "how many tools the LLM should
# see" - it's "how many candidates survive BM25 ranking, BEFORE role
# filtering removes some"). At 8 tools this returns everything anyway. At
# 100 tools, tune this based on your actual benchmark results (see the
# earlier discussion on building an eval set) - too low risks silently
# excluding a tool a multi-part question genuinely needs.
mcp = FastMCP("hr-chatbot-tools", transforms=[BM25SearchTransform(max_results=12)])


# ---------------------------------------------------------------
# Employee-facing tools (self-service only)
# ---------------------------------------------------------------

@mcp.tool()
def get_leave_balance(
    token: str,
    session_id: str = "",
    year: Annotated[int | None, Field(description="e.g. 2026. Omit for the current year.")] = None,
) -> dict:
    """Get the authenticated employee's OWN leave balance (casual/sick/earned/unpaid days remaining).

    Scope: SELF - the logged-in employee's own data only.

    Use for questions like:
    - "How much leave do I have left?"
    - "What's my sick leave balance?"
    - "How many casual days remain this year?"

    Do NOT use for: leave request history/status (use get_leave_requests),
    HR policy questions (use search_hr_policy), or another employee's
    balance (HR should use get_employee_leave_balance_for_hr instead).
    """
    return tool_impls.get_leave_balance(token=token, session_id=session_id or None, year=year)


@mcp.tool()
def get_leave_requests(
    token: str,
    session_id: str = "",
    status: Annotated[
        Literal["pending", "approved", "rejected"] | None,
        Field(description="Filter by request status. Omit to return all statuses."),
    ] = None,
) -> dict:
    """Get the authenticated employee's OWN leave request history and approval status.

    Scope: SELF - the logged-in employee's own requests only.

    Use for questions like:
    - "Show my pending leave requests"
    - "Did my leave get approved?"
    - "What leave have I applied for?"

    Do NOT use for: remaining leave balance/days (use get_leave_balance),
    or another employee's requests (HR should use
    get_team_leave_requests_for_hr instead).
    """
    return tool_impls.get_leave_requests(token=token, session_id=session_id or None, status=status)


@mcp.tool()
def get_attendance_summary(
    token: str,
    session_id: str = "",
    month: Annotated[int | None, Field(description="1-12. Omit for the current month.")] = None,
    year: Annotated[int | None, Field(description="e.g. 2026. Omit for the current year.")] = None,
) -> dict:
    """Get the authenticated employee's OWN attendance summary (present/absent/half-day counts).

    Scope: SELF - the logged-in employee's own attendance only.

    Use for questions like:
    - "How many days was I present this month?"
    - "Show my attendance for July"
    - "How many days was I absent this year?"

    Do NOT use for: another employee's attendance - if the request mentions
    a specific employee by name or id other than the caller, and the caller
    is HR, use get_employee_attendance_for_hr instead.
    """
    return tool_impls.get_attendance_summary(token=token, session_id=session_id or None, month=month, year=year)


@mcp.tool()
def get_upcoming_holidays(token: str, session_id: str = "") -> dict:
    """Get the list of upcoming company holidays.

    Scope: COMPANY-WIDE - same for every employee, not user-specific.

    Use for questions like:
    - "When is the next holiday?"
    - "What holidays are coming up?"
    - "Show me upcoming holidays"
    """
    return tool_impls.get_upcoming_holidays(token=token, session_id=session_id or None)


@mcp.tool()
def search_hr_policy(
    token: str,
    query: Annotated[str, Field(description="The policy question or topic to search for, in natural language.")],
    session_id: str = "",
) -> dict:
    """Search the company's HR policy documents (leave policy, code of conduct, benefits, etc).

    Scope: COMPANY-WIDE - searches shared policy documents, not personal records.

    Use for questions like:
    - "What's the sick leave policy?"
    - "How many days notice do I need to give for leave?"
    - "What's the company's code of conduct on X?"

    Do NOT use for: the employee's own actual leave balance or request
    status (those are real records, use get_leave_balance/get_leave_requests
    - policy documents describe rules, not an individual's current numbers).
    """
    return tool_impls.search_hr_policy(token=token, query=query, session_id=session_id or None)


# ---------------------------------------------------------------
# HR-only tools (cross-employee access)
# ---------------------------------------------------------------

@mcp.tool()
def get_employee_info_for_hr(
    token: str,
    employee_id: Annotated[int, Field(description="The target employee's numeric ID (not the caller's own ID).", gt=0)],
    session_id: str = "",
) -> dict:
    """HR ONLY: look up any employee's profile (name, email, department, designation, etc) by employee_id.

    Scope: HR - cross-employee access. Only offered to callers with the HR/admin role.

    Use for questions like:
    - "Show employee id 5's profile"
    - "What department is Ayesha Rahman in?" (if her employee_id is already known from context)

    Do NOT use for: the caller's own profile (there's no self-service
    profile tool currently - if asked, use this tool with the caller's own
    known employee_id if available in conversation context).
    """
    return tool_impls.get_employee_info_for_hr(token=token, employee_id=employee_id, session_id=session_id or None)


@mcp.tool()
def get_team_leave_requests_for_hr(
    token: str,
    employee_id: Annotated[int, Field(description="The target employee's numeric ID.", gt=0)],
    session_id: str = "",
    status: Annotated[
        Literal["pending", "approved", "rejected"] | None,
        Field(description="Filter by request status. Omit to return all statuses."),
    ] = None,
) -> dict:
    """HR ONLY: get any employee's leave request history by employee_id, optionally filtered by status.

    Scope: HR - cross-employee access. Only offered to callers with the HR/admin role.

    Use for questions like:
    - "Show pending leave requests for employee 3"
    - "Has employee 7's leave been approved?"

    Do NOT use for: the caller's own leave requests, or an employee's leave
    BALANCE (use get_employee_leave_balance_for_hr for that).
    """
    return tool_impls.get_team_leave_requests_for_hr(
        token=token, employee_id=employee_id, session_id=session_id or None, status=status
    )


@mcp.tool()
def get_employee_attendance_for_hr(
    token: str,
    employee_id: Annotated[int, Field(description="The target employee's numeric ID (not the caller's own ID).", gt=0)],
    session_id: str = "",
    month: Annotated[int | None, Field(description="1-12. Omit for the current month.")] = None,
    year: Annotated[int | None, Field(description="e.g. 2026. Omit for the current year.")] = None,
) -> dict:
    """HR ONLY: get any employee's attendance summary by employee_id, for a given month/year.

    Scope: HR - cross-employee access. Only offered to callers with the HR/admin role.

    Use for questions like:
    - "Show employee 5's attendance for July"
    - "How many days was employee 12 present this month?"

    Do NOT use for: the caller's own attendance (even HR users asking about
    "my attendance" should get get_attendance_summary, not this one).
    """
    return tool_impls.get_employee_attendance_for_hr(
        token=token, employee_id=employee_id, session_id=session_id or None, month=month, year=year
    )


@mcp.tool()
def get_employee_leave_balance_for_hr(
    token: str,
    employee_id: Annotated[int, Field(description="The target employee's numeric ID (not the caller's own ID).", gt=0)],
    session_id: str = "",
    year: Annotated[int | None, Field(description="e.g. 2026. Omit for the current year.")] = None,
) -> dict:
    """HR ONLY: get any employee's leave balance (casual/sick/earned/unpaid) by employee_id.

    Scope: HR - cross-employee access. Only offered to callers with the HR/admin role.

    Use for questions like:
    - "Show employee 1's leave balance"
    - "How much casual leave does employee 5 have left?"

    Do NOT use for: the caller's own leave balance (use get_leave_balance).
    """
    return tool_impls.get_employee_leave_balance_for_hr(
        token=token, employee_id=employee_id, session_id=session_id or None, year=year
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")