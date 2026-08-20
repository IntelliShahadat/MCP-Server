# server.py

import os
import sys
import uuid
import shutil
import tempfile
import asyncio
import httpx
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from contextlib import AsyncExitStack, asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from auth_helper import get_caller, require_hr_caller
from agent import run_chat
from rag.ingest import ingest_pdf, delete_document_vectors
from log_utils import log_event

# ---------------------------------------------------------------
# Windows fix, placed AFTER all imports deliberately: one of our
# dependencies (most likely chromadb's telemetry stack, imported above via
# rag.ingest) resets the event loop policy to SelectorEventLoopPolicy as an
# import-time side effect, which silently undoes a fix placed earlier in
# the file. Setting it here - the LAST thing touched before uvicorn/FastAPI
# actually create the event loop - guarantees nothing imported after this
# point can override it again. SelectorEventLoopPolicy cannot spawn
# subprocesses on Windows at all (a hard OS-level limitation), and
# stdio_client() below spawns mcp_protocol_server.py as a subprocess, so
# this fix is required for the MCP connection to work on Windows.
# ---------------------------------------------------------------
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

load_dotenv()
API_SERVER_URL = os.getenv("API_SERVER_URL", "http://localhost:8000")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Spawns mcp_protocol_server.py ONCE, when this server starts, and keeps
    it running as a subprocess for the server's entire lifetime - reused
    across every chat request. Spawning a fresh subprocess per request
    would reintroduce exactly the kind of per-request latency tax we
    already spent time eliminating from the .env localhost issue.
    """
    exit_stack = AsyncExitStack()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(THIS_DIR, "mcp_protocol_server.py")],
        cwd=THIS_DIR,
        # The MCP SDK's stdio_client does NOT inherit the parent process's
        # full environment by default - it builds a restricted, minimal one
        # for security. Locally this was masked because mcp_protocol_server.py
        # loads a real .env FILE from disk via load_dotenv(). On Render there
        # is no .env file - variables are injected straight into the process
        # environment - so the subprocess had no way to see API_SERVER_URL,
        # GEMINI_API_KEY, JWT_SECRET_KEY, etc. at all, and every os.getenv(...)
        # call inside it silently fell back to hardcoded defaults (hence
        # "localhost:8000" and the connection-refused errors). Explicitly
        # passing the parent's environment through fixes this on both
        # platforms - locally it's a harmless no-op since load_dotenv()
        # already supplied the same values.
        env=dict(os.environ),
    )

    read_stream, write_stream = await exit_stack.enter_async_context(stdio_client(server_params))

    session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
    await session.initialize()
    app.state.mcp_session = session

    yield  # server runs here

    await exit_stack.aclose()  # cleanly shuts down the subprocess on server exit


app = FastAPI(
    title="HR Chatbot - AI / MCP Server",
    description="Chat + RAG-powered assistant. Talks to the API server for structured "
                 "data and to the local Ollama model (swappable later) for generation, "
                 "and to a real MCP protocol server (mcp_protocol_server.py) for tool calling.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []


class ChatResponse(BaseModel):
    reply: str


@app.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    caller: dict = Depends(get_caller),
    x_session_id: str = Header(None, alias="X-Session-Id"),
):
    # session_id normally comes from the browser (created once at login,
    # reused for every request all session long). The fallback here only
    # triggers if a request somehow arrives without it (e.g. a direct API
    # call bypassing the frontend) - so nothing is ever silently unlogged.
    session_id = x_session_id or f"unscoped-{uuid.uuid4().hex[:12]}"

    log_event(session_id, "server.py", "chat", f"Received message from employee_id={caller['employee_id']}: {payload.message!r}")

    reply = await run_chat(
        user_message=payload.message,
        token=caller["token"],
        role=caller["role"],
        mcp_session=app.state.mcp_session,
        history=[m.model_dump() for m in payload.history],
        session_id=session_id,
    )

    log_event(session_id, "server.py", "chat", "Returning reply to frontend")
    return ChatResponse(reply=reply)


# ---------------------------------------------------------------
# Admin: HR document management (upload/list/delete PDFs in the vector DB)
# ---------------------------------------------------------------
@app.post("/admin/documents/upload")
async def upload_hr_document(
    file: UploadFile = File(...),
    caller: dict = Depends(get_caller),
    x_session_id: str = Header(None, alias="X-Session-Id"),
):
    require_hr_caller(caller)
    log_event(x_session_id, "server.py", "upload_hr_document", f"HR uploading document: {file.filename}")

    if not file.filename.lower().endswith(".pdf"):
        log_event(x_session_id, "server.py", "upload_hr_document", "Rejected: not a PDF", level="ERROR")
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        doc_label = file.filename.rsplit(".", 1)[0].replace(" ", "_")
        result = ingest_pdf(tmp_path, original_name=file.filename, doc_label=doc_label)
        log_event(x_session_id, "server.py", "upload_hr_document", f"Ingested {result['chunk_count']} chunks into vector DB")
    finally:
        os.remove(tmp_path)

    # Sync metadata to the API server / MySQL so the admin dashboard can list it
    resp = httpx.post(
        f"{API_SERVER_URL}/admin/documents",
        headers={"Authorization": f"Bearer {caller['token']}", "X-Session-Id": x_session_id or ""},
        params={
            "file_name": doc_label,
            "original_name": file.filename,
            "chunk_count": result["chunk_count"],
            "vector_ids": ",".join(result["vector_ids"]),
        },
    )
    resp.raise_for_status()
    return resp.json()


@app.get("/admin/documents")
def list_hr_documents(
    caller: dict = Depends(get_caller),
    x_session_id: str = Header(None, alias="X-Session-Id"),
):
    require_hr_caller(caller)
    resp = httpx.get(
        f"{API_SERVER_URL}/admin/documents",
        headers={"Authorization": f"Bearer {caller['token']}", "X-Session-Id": x_session_id or ""},
    )
    resp.raise_for_status()
    return resp.json()


@app.delete("/admin/documents/{doc_id}")
def delete_hr_document(
    doc_id: int,
    caller: dict = Depends(get_caller),
    x_session_id: str = Header(None, alias="X-Session-Id"),
):
    require_hr_caller(caller)
    log_event(x_session_id, "server.py", "delete_hr_document", f"HR removing document id={doc_id}")

    # 1. Look up metadata (to get vector ids) via the API server
    docs = httpx.get(
        f"{API_SERVER_URL}/admin/documents",
        headers={"Authorization": f"Bearer {caller['token']}", "X-Session-Id": x_session_id or ""},
    ).json()
    doc = next((d for d in docs if d["id"] == doc_id), None)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # 2. Delete vectors from ChromaDB
    delete_document_vectors(doc.get("vector_ids", "").split(",") if doc.get("vector_ids") else [])

    # 3. Delete metadata row via the API server
    resp = httpx.delete(
        f"{API_SERVER_URL}/admin/documents/{doc_id}",
        headers={"Authorization": f"Bearer {caller['token']}"},
    )
    resp.raise_for_status()
    return resp.json()


@app.get("/health")
def health_check():
    return {"status": "ok"}