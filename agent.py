# agent.py
import json
import sys
from datetime import date

from llm_client import get_llm_client
from log_utils import log_event

SYSTEM_PROMPT = f"""You are the HR Assistant for the company, speaking with a logged-in employee.
Today's date is {date.today().isoformat()}. Use this to resolve relative terms like
"this month" or "this year" into actual numbers yourself - never pass placeholder
words like "current" as a tool argument; either compute the real number or omit
the argument entirely so the tool can use its own default.
You can answer questions about their leave balance, leave requests, attendance, upcoming
holidays, and HR policies. Always use the provided tools to fetch real data rather than
guessing - never invent numbers, dates, or policy details. If a tool returns an
'error' field about authorization, tell the user plainly that you can't access that
information for them. Keep answers concise and friendly. When you cite HR policy,
mention which document it came from.
"""

MAX_TOOL_ITERATIONS = 5

# Which MCP tools each role is allowed to see. The MCP server (mcp_protocol_server.py)
# exposes ALL 8 tools to any client that connects - the actual authorization for the
# HR-only ones still lives in the API server, same as before. This filtering step is
# an extra layer on top: it stops the model from even ATTEMPTING an HR-only tool as a
# regular employee, rather than relying solely on it receiving an error back.
EMPLOYEE_TOOL_NAMES = {
    "get_leave_balance",
    "get_leave_requests",
    "get_attendance_summary",
    "get_upcoming_holidays",
    "search_hr_policy",
}
HR_ONLY_TOOL_NAMES = {
    "get_employee_info_for_hr",
    "get_team_leave_requests_for_hr",
    "get_employee_attendance_for_hr",
    "get_employee_leave_balance_for_hr",
}


def _mcp_tool_to_ollama_schema(mcp_tool) -> dict:
    """
    Converts an MCP Tool object (from mcp_session.list_tools()) into the plain
    dict format Ollama's tools= parameter expects. FastMCP auto-generated this
    schema from mcp_protocol_server.py's type hints and docstrings.

    IMPORTANT: strips 'token' and 'session_id' out of the schema shown to the
    model. mcp_protocol_server.py's functions need both as real parameters to
    actually authenticate and execute - but the LLM has no way to know a JWT
    token, and being asked to supply one confuses it into abandoning proper
    tool-calling entirely (producing malformed JSON as plain text instead).
    agent.py injects the real values into tool_args programmatically, right
    before calling mcp_session.call_tool() - the model only ever needs to
    reason about the "real" arguments a human would think about (employee_id,
    month, year, query, etc).
    """
    raw_schema = mcp_tool.inputSchema or {"type": "object", "properties": {}}
    properties = dict(raw_schema.get("properties", {}))
    properties.pop("token", None)
    properties.pop("session_id", None)

    required = [r for r in raw_schema.get("required", []) if r not in ("token", "session_id")]

    filtered_schema = {
        "type": raw_schema.get("type", "object"),
        "properties": properties,
    }
    if required:
        filtered_schema["required"] = required

    return {
        "type": "function",
        "function": {
            "name": mcp_tool.name,
            "description": mcp_tool.description or "",
            "parameters": filtered_schema,
        },
    }


def _extract_tool_result(mcp_result):
    """MCP tool call results come back as a list of content blocks (usually one
    TextContent block). FastMCP serializes a Python dict return value into a JSON
    string inside that block - this unpacks it back into a Python object so the
    rest of the agent loop can treat it exactly like a direct-call result."""
    if getattr(mcp_result, "isError", False):
        text = mcp_result.content[0].text if mcp_result.content else "Unknown MCP tool error"
        return {"error": text}
    if not mcp_result.content:
        return {}
    text = mcp_result.content[0].text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


async def run_chat(
    user_message: str,
    token: str,
    role: str,
    mcp_session,
    history: list[dict] | None = None,
    session_id: str | None = None,
) -> str:
    """
    Agent loop using a real MCP ClientSession for tool discovery/execution.

    Each tool call the model requests gets a unique id (see llm_client.py).
    That id is carried into the assistant message that requested the
    tool(s), and echoed back on each corresponding tool-result message via
    tool_call_id - the standard OpenAI/Anthropic-compatible correlation
    pattern. This matters specifically when the model requests the SAME
    tool more than once in a single turn (e.g. "compare employee 1's and
    employee 2's attendance") - without this, both results would be
    tagged only with the tool's name, and the model would have to guess
    which result belongs to which call purely from content.
    """
    llm = get_llm_client()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += (history or [])
    messages.append({"role": "user", "content": user_message})

    log_event(session_id, "agent.py", "run_chat", "Listing tools from MCP server")
    tool_list_result = await mcp_session.list_tools()

    allowed_names = EMPLOYEE_TOOL_NAMES | (HR_ONLY_TOOL_NAMES if role in ("hr", "admin") else set())
    available_mcp_tools = [t for t in tool_list_result.tools if t.name in allowed_names]
    tools = [_mcp_tool_to_ollama_schema(t) for t in available_mcp_tools]

    log_event(session_id, "agent.py", "run_chat", f"Starting agent loop, for role = {role}, Total = {len(tools)} MCP tools available")

    for iteration in range(MAX_TOOL_ITERATIONS):
        log_event(session_id, "agent.py", "run_chat", f"Iteration {iteration + 1}: calling LLM")

        # The LLM call goes out to an external provider (Gemini/OpenAI/
        # Anthropic/Ollama) over the network - it can fail for reasons that
        # have nothing to do with our own code (a transient 500 from the
        # provider's own backend, a rate limit, a timeout). Without this
        # try/except, that raises all the way up through run_chat() into
        # server.py's /chat endpoint as an unhandled exception, which
        # FastAPI turns into a bare 500 with no JSON body - and browsers
        # sometimes surface that as a generic "Failed to fetch" rather than
        # a real error message. Catching it here turns any such failure
        # into a clean, user-facing chat reply instead.
        try:
            result = llm.chat(messages, tools=tools, session_id=session_id)
        except Exception as e:
            log_event(session_id, "agent.py", "run_chat", f"LLM call failed: {e}", level="ERROR")
            return "Sorry, I'm having trouble reaching the AI service right now. Please try again in a moment."

        if not result["tool_calls"]:
            log_event(session_id, "agent.py", "run_chat", "LLM returned final answer, no more tool calls")
            return result["content"] or "I'm not sure how to answer that."

        # Record the assistant's tool-request turn WITH the tool_calls array
        # (including each call's unique id) - this is what lets the
        # following tool-result messages reference back to a specific call
        # via tool_call_id, rather than only by tool name.
        messages.append(
            {
                "role": "assistant",
                "content": result["content"] or "",
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    for call in result["tool_calls"]
                ],
            }
        )

        for call in result["tool_calls"]:
            log_event(session_id, "agent.py", "run_chat", f"LLM REQUESTED MCP TOOL = {call['name']}({call['arguments']}) [id={call['id']}]")

            tool_args = dict(call["arguments"])
            tool_args["token"] = token
            tool_args["session_id"] = session_id or ""

            try:
                mcp_result = await mcp_session.call_tool(call["name"], tool_args)
                tool_output = _extract_tool_result(mcp_result)
            except Exception as e:
                tool_output = {"error": str(e)}
                log_event(session_id, "agent.py", "run_chat", f"MCP tool {call['name']} raised: {e}", level="ERROR")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": str(tool_output),
                }
            )

    log_event(session_id, "agent.py", "run_chat", "Max tool iterations reached without a final answer", level="WARN")
    return "I looked into that but couldn't finish putting together an answer. Could you rephrase your question please ?"