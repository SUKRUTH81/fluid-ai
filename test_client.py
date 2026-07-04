"""
Quick verification script -- exercises the API in-process (no server needed)
using FastAPI's TestClient. Run with: python test_client.py

Includes the two required demo inputs:
  1. Normal business query (RAG over policy docs)
  2. Challenging query (vague issue report -> triggers ticket creation action)
plus a couple of extras (employee lookup, invalid/empty input) to show
guardrails and multiple business actions working.
"""
import json
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def ask(question, session_id="demo"):
    r = client.post("/ask", json={"question": question, "session_id": session_id})
    print(f"\n> {question}")
    print(f"  status: {r.status_code}")
    print(f"  response: {json.dumps(r.json(), indent=2)}")
    return r


print("=" * 70)
print("TEST 1: Normal business query (RAG)")
print("=" * 70)
ask("How many days of PTO do full-time employees get per year?")

print("\n" + "=" * 70)
print("TEST 2: Challenging query -- vague issue report (business action: create ticket)")
print("=" * 70)
ask("my laptop keeps disconnecting from vpn and I can't get any work done")

print("\n" + "=" * 70)
print("BONUS: Employee lookup action")
print("=" * 70)
ask("who is Priya Sharma")

print("\n" + "=" * 70)
print("BONUS: Guardrail -- empty input should be rejected with 422, not crash")
print("=" * 70)
r = client.post("/ask", json={"question": "   "})
print(f"  status: {r.status_code}")
print(f"  response: {r.json()}")

print("\n" + "=" * 70)
print("BONUS: Conversation memory -- follow-up question in same session")
print("=" * 70)
ask("What about remote work, how many days are allowed?", session_id="memtest")
ask("And what if I want to go fully remote?", session_id="memtest")

print("\n" + "=" * 70)
print("Tickets created so far:")
print("=" * 70)
print(json.dumps(client.get("/tickets").json(), indent=2))

print("\n" + "=" * 70)
print("Health check:")
print("=" * 70)
print(json.dumps(client.get("/health").json(), indent=2))
