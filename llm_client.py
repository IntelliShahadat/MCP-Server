# llm_client.py

"""
LLM abstraction layer.

Today: LLM_PROVIDER=ollama -> talks to your locally hosted Ollama model.
Later: flip LLM_PROVIDER to "openai" or "anthropic" and set the matching API
key in .env - nothing else in the RAG/agent code needs to change, because
everything else only calls `llm_client.chat(messages, tools)`.
"""
import os
import json
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()


class LLMClient:
    """Common interface every provider implementation must follow."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None, session_id: str | None = None) -> dict:
        """
        Returns a normalized dict:
        {
            "content": str | None,          # assistant text, if any
            "tool_calls": [                  # list of tool calls the model wants to make
                {"name": str, "arguments": dict, "id": str}
            ]
        }
        """
        raise NotImplementedError

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError



def _stringify_tool_call_arguments(messages: list[dict]) -> list[dict]:
    """
    OpenAI-compatible chat APIs (OpenAI, Groq, and typically Ollama too)
    require assistant messages' tool_calls[].function.arguments to be a
    JSON-ENCODED STRING, not a raw dict - per the OpenAI API spec. Our
    agent.py builds this internally as a dict (the natural Python form,
    and what Gemini's SDK actually wants instead). This returns a
    shallow-converted COPY of the messages list with that one field
    stringified, right before sending to an OpenAI-compatible provider -
    without mutating the original list, since agent.py's logging and
    internal bookkeeping still expect the dict form.
    """
    import json as _json
    converted = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            new_msg = dict(m)
            new_tool_calls = []
            for tc in m["tool_calls"]:
                new_tc = dict(tc)
                new_fn = dict(tc["function"])
                args = new_fn.get("arguments")
                if isinstance(args, dict):
                    new_fn["arguments"] = _json.dumps(args)
                new_tc["function"] = new_fn
                new_tool_calls.append(new_tc)
            new_msg["tool_calls"] = new_tool_calls
            converted.append(new_msg)
        else:
            converted.append(m)
    return converted


# ---------------------------------------------------------------
# Ollama (local) implementation - ready for now, needs Ollama running locally with the model(s) you want to use
# ---------------------------------------------------------------
class OllamaClient(LLMClient): # Call Point -> 19 (Ollama client called)
    def __init__(self):
        import ollama
        self.ollama = ollama
        self.host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        self.chat_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
        self.embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.client = ollama.Client(host=self.host)

    def chat(self, messages, tools=None, session_id: str | None = None): # Call Point -> 20  (Calling Ollama model)
        from log_utils import log_event
        import uuid
        log_event(session_id, "llm_client.py", "OllamaClient.chat", f"Calling Ollama model={self.chat_model} with {len(messages)} messages")

       ## print("Whole Message:\n\n",messages,"\n")
       ## print("Whole Tools:\n\n",tools,"\n")

        # messages = _stringify_tool_call_arguments(messages) Ollama Requires Dictionary Type Arguments, so we are not stringifying the arguments for Ollama
        response = self.client.chat( model=self.chat_model, messages=messages, tools=tools or [],) # Call Point -> 21 (Calling Specified Ollama Model to pick appropriate tool among all tools)

       ## print("LLM Response:\n\n",response,"\n")
        msg = response["message"]
       ## print("LLM Message:\n\n",msg,"\n")
        tool_calls = []
       ## print("LLM Tool call:\n\n",msg.get("tool_calls"),"\n")


        for tc in msg.get("tool_calls", []) or []:
            tool_calls.append(
                {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                    # Ollama does not reliably return a unique id per tool call
                    # (unlike OpenAI/Anthropic). Generating our own here means
                    # two calls to the SAME tool in one turn (e.g. comparing
                    # employee 1's and employee 2's attendance) get distinct
                    # ids, so their results can't be mixed up downstream - and
                    # it means this code already writes to the OpenAI-style
                    # tool_call_id convention that AnthropicClient/OpenAIClient
                    # below rely on for real, so switching providers later
                    # needs zero changes to this correlation logic.
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                }
            )
        log_event(session_id, "llm_client.py", "OllamaClient.chat", f"Ollama responded with {len(tool_calls)} tool call(s)")
        return {"content": msg.get("content"), "tool_calls": tool_calls} # Call Point -> 22 (Returning selected tools to execute)

    def embed(self, text: str) -> list[float]:
        result = self.client.embeddings(model=self.embed_model, prompt=text)
        return result["embedding"]


# ---------------------------------------------------------------
# Anthropic (Claude) implementation - ready for later, needs ANTHROPIC_API_KEY
# ---------------------------------------------------------------
class AnthropicClient(LLMClient):
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.model = os.getenv("ANTHROPIC_CHAT_MODEL", "claude-sonnet-4-6")

    def chat(self, messages, tools=None, session_id: str | None = None):
        # Anthropic expects system prompt separately and its own tool schema shape.
        system = ""
        converted = []
        for m in messages:
            if m["role"] == "system":
                system += m["content"] + "\n"
            else:
                converted.append({"role": m["role"], "content": m["content"]})

        anthropic_tools = []
        for t in tools or []:
            fn = t["function"]
            anthropic_tools.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )

        response = self.client.messages.create(
            model=self.model,
            system=system,
            messages=converted,
            tools=anthropic_tools,
            max_tokens=1024,
        )

        content_text = None
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content_text = (content_text or "") + block.text
            elif block.type == "tool_use":
                tool_calls.append({"name": block.name, "arguments": block.input, "id": block.id})

        return {"content": content_text, "tool_calls": tool_calls}

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError(
            "Anthropic has no embeddings endpoint - keep using Ollama's "
            "nomic-embed-text for RAG embeddings even after switching chat to Claude."
        )


# ---------------------------------------------------------------
# OpenAI (ChatGPT) implementation - ready for later, needs OPENAI_API_KEY
# ---------------------------------------------------------------
class OpenAIClient(LLMClient):
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    def chat(self, messages, tools=None, session_id: str | None = None):
        openai_tools = tools or []
        messages = _stringify_tool_call_arguments(messages)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=openai_tools if openai_tools else None,
        )
        msg = response.choices[0].message
        tool_calls = []
        for tc in msg.tool_calls or []:
            tool_calls.append(
                {
                    "name": tc.function.name,
                    "arguments": json.loads(tc.function.arguments),
                    "id": tc.id,
                }
            )
        return {"content": msg.content, "tool_calls": tool_calls}

    def embed(self, text: str) -> list[float]:
        result = self.client.embeddings.create(model="text-embedding-3-small", input=text)
        return result.data[0].embedding


# ---------------------------------------------------------------
# GoogleCloud (Gemini) implementation - ready for later, needs GEMINI_API_KEY
# ---------------------------------------------------------------
class GeminiClient(LLMClient):
    def __init__(self):
        from google import genai
        from google.genai import types
        self._types = types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env")

        self.client = genai.Client(api_key=api_key)
        self.model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.6-flash")
        self.embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


    def chat(self, messages, tools=None, session_id: str | None = None):
        from log_utils import log_event
        import json
        import uuid

        log_event(
            session_id,
            "llm_client.py",
            "GeminiClient.chat",
            f"Calling Gemini model={self.model} with {len(messages)} messages",
        )

        # -----------------------------
        # Convert conversation into text
        # -----------------------------
        prompt = ""

        for m in messages:
            role = m["role"]

            if role == "system":
                prompt += f"System:\n{m['content']}\n\n"

            elif role == "user":
                prompt += f"User:\n{m['content']}\n\n"

            elif role == "assistant":
                prompt += f"Assistant:\n{m.get('content','')}\n\n"

            elif role == "tool":
                prompt += (
                    f"Tool Result ({m['name']}):\n"
                    f"{m['content']}\n\n"
                )

        # -----------------------------
        # Append available tools
        # -----------------------------
        if tools:
            prompt += "Available tools:\n"

            for t in tools:
                fn = t["function"]

                prompt += (
                    f"\nTool Name: {fn['name']}\n"
                    f"Description: {fn.get('description','')}\n"
                    f"Arguments JSON Schema:\n"
                    f"{json.dumps(fn['parameters'], indent=2)}\n"
                )

            prompt += """

        If you need to use a tool, respond ONLY with JSON in exactly this format:

        {
        "tool_calls": [
            {
            "name": "<tool_name>",
            "arguments": {
                ...
            }
            }
        ]
        }

        Do not include markdown.

        If no tool is needed, answer normally.
        """

        # -----------------------------
        # Call Gemini
        # -----------------------------
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        text = response.text.strip()

        # -----------------------------
        # Try parsing tool calls
        # -----------------------------
        tool_calls = []

        try:
            parsed = json.loads(text)

            for tc in parsed.get("tool_calls", []):
                tool_calls.append(
                    {
                        "name": tc["name"],
                        "arguments": tc.get("arguments", {}),
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                    }
                )

            if tool_calls:
                text = None

        except Exception:
            pass

        log_event(
            session_id,
            "llm_client.py",
            "GeminiClient.chat",
            f"Gemini responded with {len(tool_calls)} tool call(s)",
        )

        return {
            "content": text,
            "tool_calls": tool_calls,
        }


# ---------------------------------------------------------------
# GroqCloud (Groq API) implementation - ready for later, needs GROQ_API_KEY
# ---------------------------------------------------------------
class GroqClient(LLMClient):
    def __init__(self):
        from groq import Groq
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")

    def chat(self, messages, tools=None, session_id: str | None = None):
        from log_utils import log_event
        import json as __json

        messages = _stringify_tool_call_arguments(messages)

        log_event(session_id, "llm_client.py", "GroqClient.chat", f"Calling Groq model={self.model} with {len(messages)} messages")

        response = self.client.chat.completions.create(
            model = self.model,
            messages = messages,
            tools = tools if tools else None,
        )

        msg = response.choices[0].message
        tool_calls = []
        for tc in (msg.tool_calls or []):
            tool_calls.append(
                {
                    "name": tc.function.name,
                    "arguments": __json.loads(tc.function.arguments),
                    "id": tc.id,
                }
            )

        # Cache-hit visibility: Groq reports how many prompt tokens were
        # served from cache (billed at 50% off) via usage details. Logging
        # this lets you actually SEE the caching working, rather than
        # trusting it blindly.
        cached = getattr(getattr(response.usage, "prompt_tokens_details",None), "cached_tokens", None)
        if cached:
            log_event(session_id, "llm_client.py", "GroqClient.chat", f"Cache hit: {cached} prompt tokens served from cache (50% discount)")

        log_event(session_id, "llm_client.py", "GroqClient.chat", f"Groq responded with {len(tool_calls)} tool call(s)")
        return {"content": msg.content, "tool_calls": tool_calls}

    def embed(self, text: str) -> list[float]:
        raise NotImplementedError(
            "Groq does not offer an embeddings endpoint - keep using Ollama's "
            "nomic-embed-text (or Gemini's embed_content) for RAG embeddings "
            "even when chat is routed through Groq."
        )



def get_llm_client() -> LLMClient: # Call Point -> 18 Fixing which client to call, Since we are using Ollama, so it returns OllamaClient()
    if LLM_PROVIDER == "ollama":
        return OllamaClient()
    elif LLM_PROVIDER == "anthropic":
        return AnthropicClient()
    elif LLM_PROVIDER == "openai":
        return OpenAIClient()
    elif LLM_PROVIDER == "gemini":
        return GeminiClient()
    elif LLM_PROVIDER == "groq":
        return GroqClient()
    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")
