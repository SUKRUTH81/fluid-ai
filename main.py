"""
Enterprise AI Assistant API
============================
POST /ask  -> answers questions using RAG over company policy docs,
              performs business actions (ticket creation, employee lookup),
              and maintains short conversation memory per session.

Run:
    uvicorn main:app --reload

See README.md for architecture notes and design tradeoffs.
"""
import logging
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from schemas import AskRequest, AskResponse
from rag import document_store
from actions import create_ticket, list_tickets, lookup_employee
import memory
import llm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("assistant")

app = FastAPI(
    title="Enterprise AI Assistant",
    description="AI-powered assistant with RAG, business actions, and conversation memory.",
    version="1.0.0",
)

# --------------------------------------------------------------------------
# Intent classification
# --------------------------------------------------------------------------
# Try an LLM classifier first (more robust to phrasing); fall back to a
# deterministic keyword classifier if no LLM is configured or it errors.
# This keyword fallback is also what makes the system "functional end to
# end" with zero API keys configured -- important for a reliable demo.
# --------------------------------------------------------------------------

TICKET_KEYWORDS = ["create a ticket", "open a ticket", "file a ticket", "raise a ticket",
                    "submit a ticket", "report an issue", "my laptop", "not working",
                    "broken", "issue with", "problem with", "vpn is down", "can't access"]
EMPLOYEE_KEYWORDS = ["who is", "find employee", "employee id", "contact info for",
                      "manager of", "email address for", "look up"]


def keyword_classify(question: str) -> str:
    q = question.lower()
    if any(kw in q for kw in TICKET_KEYWORDS):
        return "create_ticket"
    if any(kw in q for kw in EMPLOYEE_KEYWORDS):
        return "employee_lookup"
    return "rag_query"


def classify_intent(question: str) -> str:
    prompt = (
        "Classify the user's request into exactly one label: "
        "create_ticket, employee_lookup, rag_query, or general.\n"
        "- create_ticket: user reports a problem/issue or explicitly wants a support ticket filed\n"
        "- employee_lookup: user asks about a specific person/employee's info\n"
        "- rag_query: user asks about company policy (IT, HR, expenses, PTO, VPN, etc.)\n"
        "- general: anything else (greetings, small talk, unrelated questions)\n\n"
        f"User message: \"{question}\"\n\n"
        "Respond with only the single label, nothing else."
    )
    text, provider = llm.generate(prompt, system="You are an intent classifier. Reply with one label only.",
                                   fallback=None)
    if provider == "offline_fallback":
        return keyword_classify(question)

    label = text.strip().lower().split()[0].strip(".,\"'")
    if label not in ("create_ticket", "employee_lookup", "rag_query", "general"):
        return keyword_classify(question)
    return label


# --------------------------------------------------------------------------
# Intent handlers
# --------------------------------------------------------------------------

def handle_rag_query(question: str, session_id: str) -> AskResponse:
    results = document_store.retrieve(question, top_k=3)

    if not results:
        answer = ("I couldn't find anything in the company policy documents relevant to "
                   "that question. Could you rephrase it or specify which policy area "
                   "(IT, HR, expenses) you mean?")
        memory.add_turn(session_id, question, answer)
        return AskResponse(answer=answer, intent="rag_query", sources=[], session_id=session_id)

    context = "\n\n".join(f"[{r['source']}] {r['text']}" for r in results)
    history = memory.format_history_for_prompt(session_id)

    prompt = (
        f"{'Conversation so far:' + chr(10) + history + chr(10) + chr(10) if history else ''}"
        f"Company policy context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the context above. Be concise and specific. "
        "If the context doesn't fully answer it, say what's missing."
    )
    fallback_answer = "Based on our policy docs:\n\n" + "\n\n".join(r["text"] for r in results)

    answer, provider = llm.generate(
        prompt,
        system="You are a helpful enterprise assistant answering employee policy questions accurately and concisely.",
        fallback=fallback_answer,
    )

    memory.add_turn(session_id, question, answer)
    return AskResponse(
        answer=answer,
        intent="rag_query",
        sources=list({r["source"] for r in results}),
        session_id=session_id,
    )


def handle_create_ticket(question: str, session_id: str) -> AskResponse:
    # Simple heuristic priority detection; in production an LLM or rules
    # engine would classify severity against the priority table in the docs.
    priority = "P1" if re.search(r"\b(down|outage|urgent|critical|all users)\b", question, re.I) else \
        "P2" if re.search(r"(blocked|can'?t\s+work|cannot\s+work|"
                           r"(can'?t|cannot)\s+get.*work\s+done|"
                           r"(can'?t|cannot)\s+access|no\s+work)", question, re.I) else "P3"

    ticket = create_ticket(description=question, priority=priority)
    answer = (
        f"I've created support ticket {ticket['ticket_id']} (priority {ticket['priority']}) "
        f"for: \"{question}\". Our IT team will follow the response time for that priority "
        f"level. You can track it with ticket ID {ticket['ticket_id']}."
    )
    memory.add_turn(session_id, question, answer)
    return AskResponse(answer=answer, intent="create_ticket", action_taken=ticket, session_id=session_id)


def handle_employee_lookup(question: str, session_id: str) -> AskResponse:
    # Extract a probable name: strip common lead-in phrases.
    cleaned = re.sub(
        r"(who is|find employee|employee id for|contact info for|manager of|email address for|look up)",
        "", question, flags=re.I,
    ).strip(" ?.")

    employee = lookup_employee(cleaned) if cleaned else None

    if not employee:
        answer = (f"I couldn't find an employee matching \"{cleaned or question}\" in the directory. "
                   "Could you check the spelling or provide their full name?")
        memory.add_turn(session_id, question, answer)
        return AskResponse(answer=answer, intent="employee_lookup", session_id=session_id)

    answer = (f"{employee['name']} is a {employee['title']} in {employee['department']}. "
              f"Email: {employee['email']}. Manager: {employee['manager']}.")
    memory.add_turn(session_id, question, answer)
    return AskResponse(answer=answer, intent="employee_lookup", action_taken=employee, session_id=session_id)


def handle_general(question: str, session_id: str) -> AskResponse:
    history = memory.format_history_for_prompt(session_id)
    prompt = (
        f"{'Conversation so far:' + chr(10) + history + chr(10) + chr(10) if history else ''}"
        f"User: {question}\n\n"
        "Reply briefly and helpfully. If this seems like an enterprise assistant question "
        "you can't answer, say so plainly."
    )
    fallback = ("I'm an enterprise assistant for IT/HR policy questions, filing support tickets, "
                "and employee lookups. Could you rephrase your question around one of those?")
    answer, _ = llm.generate(prompt, system="You are a concise, helpful enterprise assistant.",
                              fallback=fallback)
    memory.add_turn(session_id, question, answer)
    return AskResponse(answer=answer, intent="general", session_id=session_id)


# --------------------------------------------------------------------------
# API routes
# --------------------------------------------------------------------------

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Main entrypoint. Pydantic has already validated/cleaned `question`
    (see schemas.py) before this function runs -- empty, oversized, or
    malformed input never reaches the routing logic below.
    """
    try:
        intent = classify_intent(request.question)
        logger.info(f"session={request.session_id} intent={intent} question={request.question!r}")

        if intent == "create_ticket":
            return handle_create_ticket(request.question, request.session_id)
        elif intent == "employee_lookup":
            return handle_employee_lookup(request.question, request.session_id)
        elif intent == "rag_query":
            return handle_rag_query(request.question, request.session_id)
        else:
            return handle_general(request.question, request.session_id)

    except Exception as e:
        # Guardrail: never let an unhandled exception surface as a raw 500
        # with a stack trace to the client. Log it, return a safe message.
        logger.exception("Unhandled error in /ask")
        return JSONResponse(
            status_code=200,
            content=AskResponse(
                answer="Something went wrong processing that request. Please try rephrasing it "
                       "or contact IT support directly if this persists.",
                intent="fallback",
                session_id=request.session_id,
            ).model_dump(),
        )


@app.get("/tickets")
def get_tickets():
    """Utility endpoint to inspect created tickets (useful for the demo video)."""
    return list_tickets()


@app.get("/health")
def health():
    llm_configured = bool(llm.ANTHROPIC_API_KEY or llm.OPENAI_API_KEY)
    return {
        "status": "ok",
        "llm_configured": llm_configured,
        "docs_loaded": len(document_store.chunks),
    }
