---
description: Use when the user asks whether an account, transaction or customer looks fraudulent, wants a fraud risk assessment, or asks about flagged transactions or mule accounts.
---
# Fraud investigation

1. **Account.** Resolve the account (number like `ACC00000042`, or via `search_customer` → accounts).
2. **Proximity to flagged activity.** `detect_fraud_patterns`: flagged-transaction influence (PageRank, 0–1; above ~0.5 is high relative to this dataset), the account's own flagged transactions, and its Leiden account community's flag rate.
3. **Linked accounts.** `find_accounts_with_high_shared_transaction_volume`: accounts sharing a large share of transactions, with owners. Shared owners or many links into a high-flag community are red flags.
4. **Live patterns.** `find_money_cycles` for the account (money that leaves and comes back through 2–4 transfers), and `trace_connection_to_frozen` from the owner or account (how many hops to a frozen account, and through whom). Both run live in the graph engine.
5. **Lookalike decisions.** `find_precedents` with category `fraud` and a scenario describing the pattern; check how similar cases were resolved.
6. **Assess.** Give a risk level (low / medium / high / critical) with the specific signals behind it, ranked by weight, and recommended next steps (monitor, hold, escalate to fraud ops, file SAR). Be explicit about what the graph signals do and don't prove.
7. **Offer to record** the assessment as a `fraud` decision.
