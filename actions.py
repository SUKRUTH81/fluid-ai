"""
Business actions the assistant can take. Each is deliberately simple and
uses mock/local data, per the challenge rules ("action may be simulated
using mock data"), but is wired up as a real callable action rather than
a hardcoded string -- swapping `_save_tickets`/`_load_employees` for real
DB or Jira/ServiceNow API calls is the only change needed to go to prod.
"""
import json
import os
import uuid
from datetime import datetime, timezone

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TICKETS_FILE = os.path.join(DATA_DIR, "tickets.json")
EMPLOYEES_FILE = os.path.join(DATA_DIR, "employees.json")


def _load_tickets() -> list[dict]:
    if not os.path.exists(TICKETS_FILE):
        return []
    with open(TICKETS_FILE, "r") as f:
        return json.load(f)


def _save_tickets(tickets: list[dict]) -> None:
    with open(TICKETS_FILE, "w") as f:
        json.dump(tickets, f, indent=2)


def create_ticket(description: str, priority: str = "P3") -> dict:
    """Simulates creating a ticket in a system like Jira/ServiceNow/Zendesk."""
    tickets = _load_tickets()
    ticket = {
        "ticket_id": f"TCK-{str(uuid.uuid4())[:8].upper()}",
        "description": description,
        "priority": priority if priority in ("P1", "P2", "P3", "P4") else "P3",
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(ticket)
    _save_tickets(tickets)
    return ticket


def list_tickets() -> list[dict]:
    return _load_tickets()


def lookup_employee(name_query: str) -> dict | None:
    """Simulates a lookup against an HRIS / directory service."""
    with open(EMPLOYEES_FILE, "r") as f:
        employees = json.load(f)

    name_query = name_query.lower().strip()
    for emp in employees:
        if name_query in emp["name"].lower():
            return emp
    return None
