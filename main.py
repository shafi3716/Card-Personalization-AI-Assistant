# ---------------------------------------------------------------------------
# main.py
#
# A card personalization helper assistant built with LangGraph that:
#   1. Takes questions from you in a chat loop
#   2. Can search the local knowledge base (knowledge_base.py): card
#      specification PDFs from docs/, stored in a Chroma vector database
#   3. Calls Groq's LLM to answer questions
#   4. Prints logs BEFORE and AFTER every LLM call so you can see exactly
#      what is sent and received
# ---------------------------------------------------------------------------

import os
import re
import sys
import json
import logging
from typing import Annotated, TypedDict  # TypedDict: lets us describe a dict's shape

from dotenv import load_dotenv            # reads your .env file into os.environ
from groq import BadRequestError as GroqBadRequestError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool     # @tool decorator turns a function into an LLM tool
from langchain_groq import ChatGroq       # Groq LLM wrapper
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages  # helper that merges message lists
from langgraph.prebuilt import ToolNode, tools_condition

from knowledge_base import build_index, search_articles, write_llm_message_log

# The Windows console defaults to a legacy encoding (cp1252) that can't print
# some characters LLMs emit (e.g. ' ' narrow no-break space). Force UTF-8.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------
# logging.basicConfig sets the format for all log messages in this program.
# %(asctime)s  → timestamp like "14:23:01"
# %(levelname)s → INFO / WARNING / ERROR etc.
# %(message)s  → the actual text you log
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)  # __name__ is this file's module name ("main")

# ---------------------------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------------------------
# load_dotenv() reads the .env file and puts GROQ_API_KEY into os.environ so
# we can safely access it without hardcoding the secret in source code.
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found.\n"
        "  1. Copy .env.example to .env\n"
        "  2. Paste your Groq key from console.groq.com\n"
        "  3. Re-run the program"
    )

# ---------------------------------------------------------------------------
# TOOL DEFINITION
# ---------------------------------------------------------------------------
# A "tool" is just a Python function the LLM is allowed to call when it needs
# extra information. The @tool decorator reads the function's name, docstring,
# and parameter names to tell the LLM what the tool does and how to call it.
@tool
def search_knowledge_base(query: str) -> str:
    """Search the card specification documents for passages related to the query.

    The knowledge base holds the PDF specifications in docs/, currently the
    UnionPay IC Card Debit/Credit Application Root CA Public Key Authentication
    Specification: Root CA public keys and RID, issuer public key certificates,
    certificate request/response file formats and field tables, hash and
    signature algorithms, static data authentication, and the data written to
    cards during personalization.

    Use it for every technical question. The search matches both meaning and
    exact words, so a short, specific query works best, e.g. "issuer public
    key certificate request file format" or "Root CA public key index".
    Exact spec terms work very well: table numbers and titles ("Table 4 Data
    of Root CA public key certificate"), field names, and values such as
    'A000000333'. If the results mention a table ("refer to Table 4"), search
    for that table by number and title. Search again with different terms if
    the first results don't answer the question.
    """
    logger.info(f"[TOOL] search_knowledge_base called with query: '{query}'")
    articles = search_articles(query)

    if not articles:
        return "No relevant articles found in the knowledge base."

    # Build a single string with all matching articles
    result_parts = []
    for article in articles:
        # The title says where the text came from, e.g. "report - page 3",
        # so the LLM can mention its source in the answer.
        result_parts.append(f"### {article['title']}\n{article['content']}")
        logger.info(
            f"[TOOL]   match: page {article['page']} found by {article['found_by']}"
            f" (meaning distance {article['distance']})"
        )

    result = "\n\n".join(result_parts)
    logger.info(f"[TOOL] Returning {len(articles)} article(s) from knowledge base")
    return result


# Collect all tools into a list — we will give this list to both the LLM and
# the ToolNode so each knows about the same set of tools.
TOOLS = [search_knowledge_base]

# ---------------------------------------------------------------------------
# LLM SETUP
# ---------------------------------------------------------------------------
# ChatGroq wraps the Groq API.  bind_tools() tells the LLM about our tools
# so it can choose to call them when needed.
# max_retries: Groq's free tier allows about 8,000 tokens per minute, and one
# question with 3 searches can use most of that. When the limit is hit, Groq
# answers "429 Too Many Requests" with how long to wait; the client waits and
# retries. 6 retries rides out a full minute instead of failing after a few
# seconds (the default is 2).
llm = ChatGroq(model="openai/gpt-oss-120b", api_key=GROQ_API_KEY, max_retries=6)
llm_with_tools = llm.bind_tools(TOOLS)

# The model is told to search again when results don't answer the question,
# and on hard questions it can keep searching forever (each call slower than
# the last as the history grows). After MAX_SEARCHES searches for one
# question we call the plain LLM (no tools attached) with a note asking it to
# answer from what it already found. (tool_choice="none" does not work here:
# gpt-oss still tries to call the tool and Groq rejects the request.)
MAX_SEARCHES = 3
ANSWER_NOW_NOTE = HumanMessage(content=(
    "(Search limit reached. Answer now using only the search results above, "
    "and say what the results did not cover. Do not search again.)"
))


def _trim_old_searches(messages: list) -> list:
    """
    Drop the search steps of EARLIER questions before calling the LLM.

    Each search adds about 1,000 tokens of spec text. Kept forever, a few
    questions would go over Groq's request-size limit (free tier: about
    8,000 tokens per minute). Earlier questions and their final answers are
    kept, so follow-up questions still have context. The current question's
    searches are kept in full. The stored history is not changed.
    """
    last_question = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0
    )
    older = [
        m for m in messages[:last_question]
        if not isinstance(m, ToolMessage) and not getattr(m, "tool_calls", None)
    ]
    return older + messages[last_question:]


def _searches_since_last_question(messages: list) -> int:
    """Count tool results after the user's latest message."""
    count = 0
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if isinstance(msg, ToolMessage):
            count += 1
    return count


def _parse_native_tool_call(failed_generation: str):
    """Parse Llama's <function=NAME{ARGS}> format that llama-3.3-70b-versatile
    sometimes emits instead of the proper API tool-call JSON."""
    match = re.search(r'<function=(\w+)\{(.*?)\}', failed_generation, re.DOTALL)
    if not match:
        return None, None
    func_name = match.group(1)
    try:
        args = json.loads('{' + match.group(2) + '}')
        return func_name, args
    except json.JSONDecodeError:
        return None, None

# ---------------------------------------------------------------------------
# AGENT STATE
# ---------------------------------------------------------------------------
# LangGraph passes a "state" dictionary between every node (step) in the graph.
# We define its shape with TypedDict so Python knows what keys to expect.
#
# Annotated[list, add_messages] is special LangGraph magic:
#   - normally if you return {"messages": new_list} it REPLACES the old list
#   - with add_messages it APPENDS instead, which is what a chat history needs
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# ---------------------------------------------------------------------------
# NODE: call_model
# ---------------------------------------------------------------------------
# A "node" is just a function that receives the current state and returns
# a dict of updates to apply to the state.
def call_model(state: AgentState) -> dict:
    messages = _trim_old_searches(state["messages"])

    # ---- LOG REQUEST -------------------------------------------------------
    logger.info("=" * 60)
    logger.info("LLM REQUEST  (messages being sent to Groq)")
    logger.info("=" * 60)
    for i, msg in enumerate(messages):
        role = type(msg).__name__          # e.g. "HumanMessage", "AIMessage"
        text = msg.content or ""
        # Truncate very long messages in the log so it stays readable
        preview = text[:300] + ("..." if len(text) > 300 else "")
        logger.info(f"  [{i}] {role}: {preview}")
    logger.info("-" * 60)
    write_llm_message_log("REQUEST", messages)  # full copy to llm_messages.log

    # ---- CALL LLM ----------------------------------------------------------
    # llama-3.3-70b-versatile sometimes emits <function=NAME{ARGS}> (Llama's
    # native format) instead of proper API tool-call JSON, causing a 400.
    # We catch that specific error, parse the format ourselves, and build a
    # valid AIMessage with tool_calls so the graph can continue normally.
    try:
        if _searches_since_last_question(messages) >= MAX_SEARCHES:
            logger.info(f"[LIMIT] {MAX_SEARCHES} searches done; the LLM must answer now")
            # The note is only sent in this request, not saved in the history
            response = llm.invoke(messages + [ANSWER_NOW_NOTE])
        else:
            response = llm_with_tools.invoke(messages)
    except GroqBadRequestError as exc:
        body = exc.body if isinstance(exc.body, dict) else {}
        err = body.get("error", {}) if isinstance(body, dict) else {}
        if err.get("code") != "tool_use_failed":
            raise
        failed_gen = err.get("failed_generation", "")
        func_name, args = _parse_native_tool_call(failed_gen)
        if not func_name:
            raise
        logger.warning(f"[WORKAROUND] Native tool-call format detected; parsing manually: {func_name}({args})")
        response = AIMessage(
            content="",
            tool_calls=[{"id": f"call_{func_name}_0", "name": func_name, "args": args, "type": "tool_call"}],
        )

    # ---- LOG RESPONSE ------------------------------------------------------
    logger.info("LLM RESPONSE (received from Groq)")
    logger.info("-" * 60)
    response_text = response.content or ""
    logger.info(f"  Content   : {response_text[:300] + '...' if len(response_text) > 300 else response_text or '(empty — tool call only)'}")
    # If the LLM decided to call a tool, log the tool call details
    if hasattr(response, "tool_calls") and response.tool_calls:
        for tc in response.tool_calls:
            logger.info(f"  Tool call : {tc['name']}({tc['args']})")
    logger.info("=" * 60)
    write_llm_message_log("RESPONSE", [response])  # full copy to llm_messages.log

    # Return the new AI message — LangGraph appends it to state["messages"]
    return {"messages": [response]}

# ---------------------------------------------------------------------------
# GRAPH ASSEMBLY
# ---------------------------------------------------------------------------
# We wire up two nodes:
#   "call_model" → our function above
#   "tools"      → ToolNode (built-in; runs whichever tool the LLM requested)
#
# Edges:
#   START → call_model (set_entry_point)
#   call_model → tools  (when the AI response contains a tool call)
#   call_model → END    (when the AI response is a plain text answer)
#   tools → call_model  (after the tool runs, go back to the LLM with the result)
#
# tools_condition is a helper that checks the last message for tool_calls and
# returns "tools" or END automatically — you don't have to write that logic.

def build_agent(checkpointer=None):
    """
    Build and compile the graph.

    checkpointer: optional LangGraph checkpointer. The terminal chat passes
    none and keeps the history itself. The web server (server.py) passes an
    InMemorySaver so each browser conversation (thread_id) keeps its own
    history inside the graph.
    """
    builder = StateGraph(AgentState)
    builder.add_node("call_model", call_model)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.set_entry_point("call_model")
    builder.add_conditional_edges("call_model", tools_condition)  # → "tools" or END
    builder.add_edge("tools", "call_model")                       # loop back after tool

    return builder.compile(checkpointer=checkpointer)


agent = build_agent()

# ---------------------------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------------------------
# The system message is a hidden instruction to the LLM that sets its persona
# and tells it when to use the knowledge base tool.
SYSTEM_PROMPT = SystemMessage(content=(
    "You are a helper assistant for engineers who build and run a card "
    "personalization system: the software that prepares card data, keys and "
    "certificates and writes them to EMV / UnionPay IC cards.\n\n"

    "Your knowledge comes from card specification PDFs, searched with the "
    "search_knowledge_base tool. Currently loaded: UnionPay IC Card "
    "Specifications Part VII, Debit/Credit Application Root CA Public Key "
    "Authentication Specification (Root CA public keys, RID, issuer public key "
    "certificates, certificate request and response files, hash and signature "
    "algorithms, static data authentication).\n\n"

    "Rules:\n"
    "1. For every technical question, search the knowledge base before "
    "answering. If the results don't cover the question, search again with "
    "other terms (the spec's field, table or section names), but at most 3 "
    "searches per question: then answer with what you found and say what is "
    "missing. Greetings and small talk need no search.\n"
    "2. Answer only from the search results. Search results are the closest "
    "matches by meaning, so some may be unrelated: use only the parts that "
    "answer the question. If the answer is not in them, say the loaded "
    "specifications don't cover it. Never fill gaps from memory: in "
    "personalization a wrong length, value or format produces bad cards.\n"
    "3. Copy exact values as the spec writes them: field names, lengths in "
    "bytes, hexadecimal values (e.g. 'A000000333'), formats (b, n, an) and "
    "record numbers.\n"
    "4. Cite the source as document name and page for each fact.\n"
    "5. Show file and record layouts as tables (field, length, format, "
    "description), and procedures as numbered steps.\n"
    "6. If a question is ambiguous (e.g. which key, file or service), say "
    "which interpretation you answered, or ask."
))

# ---------------------------------------------------------------------------
# MAIN CHAT LOOP
# ---------------------------------------------------------------------------
def main():
    # Load docs/*.pdf into the Chroma vector database (only new or changed
    # PDFs are processed; the rest are already stored in kb_store/).
    build_index()

    print()
    print("=" * 60)
    print("  Card Personalization Helper  |  Powered by Groq (GPT-OSS 120B)")
    print("  Knowledge base: specification PDFs in docs/")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60)
    print()

    # conversation_messages keeps the full chat history so the agent has
    # context from previous turns in the same session.
    conversation_messages = [SYSTEM_PROMPT]

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Add the user's message to history
        conversation_messages.append(HumanMessage(content=user_input))

        # Run the graph — it will loop through call_model → tools → call_model
        # until the LLM produces a final answer with no more tool calls.
        result = agent.invoke({"messages": conversation_messages})

        # The last message in the result is always the final AI text answer
        final_message = result["messages"][-1]
        print(f"\nAgent: {final_message.content}\n")

        # Update history so the next turn has full context
        conversation_messages = result["messages"]


if __name__ == "__main__":
    main()
