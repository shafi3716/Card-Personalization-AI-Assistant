# ---------------------------------------------------------------------------
# server.py
#
# Web version of the Card Personalization Helper.
#
#   GET  /      -> the chat page (static/index.html)
#   GET  /info  -> which spec documents are indexed (for the page's sidebar)
#   POST /chat  -> answers one question as a stream of Server-Sent Events (SSE)
#
# SSE is a simple way for a server to keep sending small messages over one
# HTTP response. Each message looks like this (blank line at the end):
#
#   event: token
#   data: {"text": "The RID is"}
#
# Events sent by /chat:
#   tool    {"query": "..."}        the agent is searching the specs
#   sources {"titles": ["..."]}     which document pages the search returned
#   token   {"text": "..."}         the next piece of the answer text
#   error   {"message": "..."}      something went wrong
#   done    {}                      the answer is complete
#
# Start it:  uv run uvicorn server:app --reload
# Then open: http://127.0.0.1:8000
# ---------------------------------------------------------------------------

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from groq import RateLimitError
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from knowledge_base import build_index, list_documents
from main import SYSTEM_PROMPT, build_agent, logger

STATIC_DIR = Path(__file__).parent / "static"

# The checkpointer stores each conversation's messages inside the graph,
# keyed by thread_id (one per browser chat). It lives in memory, so all
# conversations are forgotten when the server restarts.
agent = build_agent(checkpointer=InMemorySaver())

# The search tool returns passages under "### <document> - page <n>" headings
TITLE_PATTERN = re.compile(r"^### (.+)$", re.MULTILINE)


# ---------------------------------------------------------------------------
# APP SETUP
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: load new or changed PDFs into Chroma
    build_index()
    yield


app = FastAPI(title="Card Personalization Helper", lifespan=lifespan)


class ChatRequest(BaseModel):
    """The JSON body the page sends to POST /chat."""
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str = Field(min_length=1, max_length=100)  # one per conversation


# ---------------------------------------------------------------------------
# STREAMING
# ---------------------------------------------------------------------------
def sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event. Data is JSON so newlines are safe."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_answer(request: ChatRequest):
    """
    Run the agent for one question and yield SSE events as things happen.

    stream_mode=["messages", "updates"] makes LangGraph give us two kinds of
    items:
      ("messages", (chunk, metadata)) - small pieces of LLM output as they
                                         arrive from Groq (used for tokens)
      ("updates", {node: update})     - what each node returned when it
                                         finished (used for tool calls and
                                         search results)
    """
    config = {"configurable": {"thread_id": request.thread_id}}

    # First message of a conversation? Then start it with the system prompt.
    state = await agent.aget_state(config)
    new_messages = [] if state.values.get("messages") else [SYSTEM_PROMPT]
    new_messages.append(HumanMessage(content=request.message))
    logger.info(f"[WEB] thread {request.thread_id[:8]}: {request.message[:100]}")

    try:
        async for mode, item in agent.astream(
            {"messages": new_messages}, config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                chunk, metadata = item
                # Only text the LLM writes (not tool results, which also pass by)
                if (
                    isinstance(chunk, AIMessageChunk)
                    and metadata.get("langgraph_node") == "call_model"
                    and isinstance(chunk.content, str)
                    and chunk.content
                ):
                    yield sse("token", {"text": chunk.content})

            elif mode == "updates":
                for node, update in item.items():
                    for message in (update or {}).get("messages", []):
                        if node == "call_model":
                            for tool_call in getattr(message, "tool_calls", None) or []:
                                yield sse("tool", {"query": tool_call["args"].get("query", "")})
                        elif isinstance(message, ToolMessage):
                            titles = TITLE_PATTERN.findall(str(message.content))
                            yield sse("sources", {"titles": titles})

        yield sse("done", {})

    except RateLimitError:
        logger.warning("[WEB] Groq rate limit reached")
        yield sse("error", {"message": (
            "Groq's rate limit was reached (the free tier allows about 8,000 "
            "tokens per minute). Wait a minute and ask again."
        )})

    except Exception as exc:  # show the problem in the page instead of a dead stream
        logger.exception("[WEB] answer failed")
        yield sse("error", {"message": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/info")
async def info():
    """What the page's sidebar shows: the indexed spec documents."""
    return {"documents": list_documents()}


@app.post("/chat")
async def chat(request: ChatRequest):
    return StreamingResponse(
        stream_answer(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",   # never cache a live stream
            "X-Accel-Buffering": "no",     # tell proxies (nginx) not to buffer it
        },
    )


if __name__ == "__main__":
    # Also runnable as: uv run python server.py
    # 127.0.0.1 = only this computer can open it. The specs are confidential,
    # so don't change this to 0.0.0.0 without thinking about who can reach it.
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000)
