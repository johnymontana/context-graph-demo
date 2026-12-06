---
description: Use when the user asks for a policy exception or override (e.g. trading limit override, fee waiver, threshold exception), or whether one was justified.
---
# Exception request

1. **Policy.** `get_policy` for the policy being excepted; note the threshold and who may approve exceptions.
2. **Past exceptions.** `find_precedents` with a scenario naming the exception; focus on results whose decision type is `exception` or `override`. For the closest ones, `get_causal_chain` (direction `effects`) to see what followed: did the exception lead to losses, rejections or escalations?
3. **Community context.** `find_decision_community` on the closest precedent: the community's rejection rate shows how contested this kind of decision is.
4. **Justify.** Recommend grant / deny / escalate with a justification that cites the precedents and their downstream effects, the conditions to attach (limits, expiry, monitoring), and the approver level required.
5. **Record with approval.** If the user wants it recorded, call `record_decision` with decision type `exception` (or `escalation`), the precedent ids and policy ids. The call waits for a person to approve it; if it is denied, nothing is written; say so.
