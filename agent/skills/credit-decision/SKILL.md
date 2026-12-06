---
description: Use when the user asks whether to approve, reject or adjust a credit decision (credit limit increase, loan, overdraft), or wants a credit recommendation for a customer.
---
# Credit decision

1. **Profile.** `search_customer`, then `get_customer_decisions` for the customer: risk score, accounts and balances, prior credit decisions and their outcomes.
2. **Precedents.** `find_precedents` with category `credit` and a scenario that names the request and the customer's key facts (e.g. "credit limit increase to $25k, risk score 0.42, two prior rejections"). Then `find_similar_decisions` on the most relevant prior decision about this customer, if there is one.
3. **Policy.** `get_policy` with a query naming the request (e.g. "credit limit increase"). Compare the request against thresholds.
4. **Recommend.** Give: recommendation (approve / reject / approve with conditions / escalate), confidence 0–1, risk factors, the precedents cited (with why each matched), the policies applied, and whether escalation is required. Present it as a compact table plus two or three sentences of reasoning.
5. **Offer to record.** If the user agrees, call `record_decision` (category `credit`) with the customer id, the cited precedent ids and policy ids, risk factors and confidence.
