"""AAI-0002-W3-02: Implement Tool Execution Dispatch Loop"""

# AI calls use YOUR free Gemini key: click "AI key" in the toolbar once to connect it.
# Never paste the key into this file.
import csv
from ai import ask

tickets = list(csv.DictReader(open("datasets/support_tickets.csv")))[:3]
for t in tickets:
    result = ask(
        f"Classify this support message into Billing, Delivery, Product, Account or Technical: {t['customer_message']}",
        system="Reply as JSON with keys category and reason.",
        json=True,
    )
    print(t["ticket_id"], result)
