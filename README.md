# fluid-ai

# Enterprise AI Assistant

A small, production-shaped FastAPI service that answers employee questions
using retrieval-augmented generation (RAG) over company policy docs, and
performs business actions (support ticket creation, employee directory
lookup) — built for the 60-minute AI Solutions Engineer challenge.

## Quickstart

```bash
pip install -r requirements.txt

# Optional — the app works fully offline without either of these,
# using a deterministic rule-based fallback. Set one for real LLM answers.
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...

uvicorn main:app --reload
```

Then either:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of PTO do full-time employees get?"}'
```

or run `python test_client.py` for a scripted run of all test cases
in-process (no server needed).

Interactive API docs: `http://localhost:8000/docs`

## Architecture

```
Client
  │  POST /ask {question, session_id}
  ▼
schemas.py       -- Pydantic validation & guardrails (length, empty-input)
  ▼
main.py:ask()
  ├── classify_intent()          -- LLM classifier, falls back to keyword rules
  │
  ├── intent = rag_query      → rag.py (TF-IDF retrieval over data/docs/*.txt)
  │                              + llm.generate() for a grounded answer
  │
  ├── intent = create_ticket  → actions.py:create_ticket()  (mock ticket system)
  ├── intent = employee_lookup→ actions.py:lookup_employee() (mock directory)
  └── intent = general        → llm.generate() direct answer
  ▼
memory.py        -- per-session conversation history (last 6 turns)
  ▼
AskResponse JSON
```

**Components**

| File | Responsibility |
|---|---|
| `main.py` | Routing/orchestration, intent classification, error handling |
| `schemas.py` | Request/response models + input validation (guardrail) |
| `rag.py` | Document loading + TF-IDF retrieval (the RAG improvement) |
| `actions.py` | Business actions: ticket creation, employee lookup |
| `memory.py` | Per-session conversation memory |
| `llm.py` | Multi-provider LLM client with offline fallback |
| `data/docs/*.txt` | Mock company policy documents (IT + HR) |
| `data/employees.json` | Mock employee directory |
| `data/tickets.json` | Created at runtime; acts as the mock ticket store |

## The mandatory "one improvement": Retrieval from documents (RAG)

Basic version of this assistant would be: stuff the whole policy text into
every prompt, or worse, just let the LLM guess from training data. Instead:

1. `rag.py` chunks the policy docs by paragraph at startup.
2. A `TfidfVectorizer` builds a sparse vector space over those chunks.
3. On each `rag_query`, the question is vectorized and compared via cosine
   similarity against all chunks; only the top-3 chunks **above a minimum
   similarity threshold** are passed to the LLM as context.
4. The response includes a `sources` field listing which doc(s) the answer
   drew from — for auditability, since this is an enterprise context.

This means: (a) irrelevant questions don't get forced/fabricated context,
(b) the prompt stays small and cheap regardless of how large the doc
corpus grows, and (c) answers are grounded and traceable to a source file.

I also layered in three smaller improvements since they were nearly free
given the RAG work: **conversation memory** (`memory.py`), **request
validation/guardrails** (`schemas.py`), and **error handling/fallback
logic** (`llm.py`'s provider chain + the try/except in `main.py:ask()`
that guarantees a 200 with a safe message instead of a raw 500).

## Business action implemented

**Support ticket creation** (`actions.py:create_ticket`) — when the intent
classifier detects an issue report (e.g. "my VPN keeps dropping"), the
system:
1. Infers a priority (P1–P4) from keywords, based on the priority table
   defined in `data/docs/it_policy.txt`.
2. Writes a ticket record with a generated ID to `data/tickets.json`
   (simulating a Jira/ServiceNow/Zendesk API call).
3. Returns the ticket ID and priority to the user.

A second action, **employee directory lookup**, is also implemented as a
bonus to show the pattern generalizes.

## Test inputs

**1. Normal business query:**
> "How many days of PTO do full-time employees get per year?"

Routed to `rag_query` → retrieves the PTO paragraph from `hr_policy.txt` →
LLM (or fallback) answers grounded in that text, citing the source file.

**2. Challenging query (ambiguous + requires action):**
> "my laptop keeps disconnecting from vpn and I can't get any work done"

This is informal, has no explicit "create a ticket" phrasing, and mixes an
IT policy topic (VPN) with a complaint. The classifier recognizes it as an
issue report rather than a policy question, routes to `create_ticket`,
infers **P2** priority (user is blocked from working — matches the
priority table's P2 definition), and returns a real ticket ID.

Run both via `python test_client.py`.

## Debugging note

Initial priority-inference regex only matched exact phrases like
`"blocked"` or `"can't work"`. The challenging test input — *"can't get
any work done"* — didn't match either pattern and silently fell through to
the default P3, which is wrong per the policy doc (a user fully blocked
from working is P2). Caught this by actually running the ambiguous test
case rather than assuming the happy path, and widened the regex to cover
paraphrased blocking language. This is exactly why the challenge asks for
a *challenging* input, not just a clean one — it surfaces classifier edge
cases that a normal query never would.

## Tradeoffs

**Accuracy vs. development time (TF-IDF vs. embeddings for RAG):** I used
TF-IDF/cosine-similarity retrieval instead of an embeddings-based vector
DB. For a handful of static policy docs, TF-IDF retrieves correctly and
needs zero external calls, zero API cost, and zero infra — appropriate for
a 60-minute build. It would *not* scale well to semantically similar but
lexically different phrasing (e.g. "leave for a new baby" vs "parental
leave") or to a large, frequently changing corpus. In a real production
system I'd swap `rag.py`'s retrieval for embedding-based similarity search
(e.g. pgvector or a managed vector store) — the `retrieve()` interface was
kept narrow specifically so that swap is contained to one file.

**Simplicity vs. scalability (in-memory/file-based state):** Ticket
storage is a JSON file and conversation memory is an in-process dict.
This is trivially simple and fine for a single-instance demo, but won't
survive a restart cleanly at scale or work across multiple API instances.
Production would move tickets to a real DB/ticketing API and memory to
Redis with a TTL — again, both were built behind small function
interfaces (`actions.py`, `memory.py`) so the storage swap doesn't ripple
into `main.py`.
