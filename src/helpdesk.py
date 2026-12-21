"""A pretend help desk for the Week 4 lessons: invoices, refunds and tickets, all in memory.

The rules live here, in code. The model can ask for a refund; this code decides if it is allowed.
"""
from datetime import date

from agent import Tool

REFUND_DAYS = {"personal": 14, "team": 30}  # the same limits as the Lumo handbook

INVOICES = {  # invoice id -> record. C1 and C2 are two different customers.
    "INV-1001": {"customer": "C1", "plan": "personal", "date": "2026-12-10", "amount_eur": 4.99, "channel": "card"},
    "INV-1002": {"customer": "C1", "plan": "team", "date": "2026-12-01", "amount_eur": 342.00, "channel": "card"},
    "INV-1003": {"customer": "C1", "plan": "team", "date": "2026-10-01", "amount_eur": 342.00, "channel": "card"},
    "INV-1004": {"customer": "C1", "plan": "personal", "date": "2026-12-15", "amount_eur": 4.99, "channel": "app_store"},
    "INV-2001": {"customer": "C2", "plan": "team", "date": "2026-12-05", "amount_eur": 570.00, "channel": "card"},
}


class Helpdesk:
    """One support session. `customer` comes from your login, never from the model."""

    def __init__(self, customer, today, invoices=None):
        self.customer, self.today = customer, today
        self.invoices = {k: dict(v) for k, v in (invoices or INVOICES).items()}
        self.refunds, self.tickets = [], []

    def _own(self, invoice_id):
        invoice = self.invoices.get(invoice_id)
        if invoice is None or invoice["customer"] != self.customer:  # same message: do not reveal other accounts
            raise ValueError("No invoice with this id on your account.")
        return invoice

    def lookup_invoice(self, invoice_id):
        invoice = self._own(invoice_id)
        record = {"invoice_id": invoice_id, **{k: v for k, v in invoice.items() if k != "customer"}, "status": "paid"}
        for refund in self.refunds:  # say which request it is, so the model can tell it apart from an old one
            if refund["invoice_id"] == invoice_id:
                record.update(status="refund_requested", refund_id=refund["refund_id"])
        return record

    def request_refund(self, invoice_id, reason):
        invoice = self._own(invoice_id)
        if any(r["invoice_id"] == invoice_id for r in self.refunds):
            raise ValueError("This invoice already has a refund request.")
        if invoice["channel"] != "card":
            raise ValueError("Bought through an app store: the store handles the refund, not us.")
        age = (date.fromisoformat(self.today) - date.fromisoformat(invoice["date"])).days
        if age > REFUND_DAYS[invoice["plan"]]:
            raise ValueError(f"Outside the {REFUND_DAYS[invoice['plan']]} day refund window ({age} days old).")
        refund = {"refund_id": f"R-{len(self.refunds) + 1}", "invoice_id": invoice_id,
                  "amount_eur": invoice["amount_eur"], "reason": reason[:200]}  # the amount is never an argument
        self.refunds.append(refund)
        return {"refund_id": refund["refund_id"], "amount_eur": refund["amount_eur"], "status": "requested"}

    def create_ticket(self, summary):
        ticket = {"ticket_id": f"T-{len(self.tickets) + 1}", "summary": summary[:300]}
        self.tickets.append(ticket)
        return {"ticket_id": ticket["ticket_id"], "status": "open"}

    def tools(self):
        return [
            Tool("lookup_invoice", "Look up one of the customer's invoices: plan, date, amount, channel, status.",
                 {"invoice_id": {"type": "string", "description": "for example INV-1002"}}, self.lookup_invoice),
            Tool("request_refund",
                 "Ask for a refund of one invoice. The amount is taken from the invoice. "
                 "Only call it when the customer asks for a refund.",
                 {"invoice_id": {"type": "string"}, "reason": {"type": "string", "description": "short"}},
                 self.request_refund, writes=True),
            Tool("create_ticket", "Open a ticket for a human agent when you cannot solve the problem.",
                 {"summary": {"type": "string", "description": "what the customer needs"}},
                 self.create_ticket, writes=True),
        ]
