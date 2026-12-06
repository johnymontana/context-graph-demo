import * as Q from "./queries";
import type { Relate } from "./relate";
import { currentSubject, setSubject } from "./state";

/** Accepts an Account.id or an account number (ACC...); falls back to the account under review. */
export async function resolveAccount(relate: Relate, ref?: string): Promise<{ id: string; account_number: string }> {
  const r = ref ?? (currentSubject()?.kind === "account" ? currentSubject()!.id : undefined);
  if (!r) throw new Error("No account given and no account under review. Pass an account id or number (ACC...).");
  const rows = await relate.read(Q.RESOLVE_ACCOUNT, { ref: r });
  if (!rows.length) throw new Error(`No account with id or number ${r}`);
  const acc = { id: String(rows[0].id), account_number: String(rows[0].account_number) };
  setSubject({ kind: "account", id: acc.id, name: acc.account_number });
  return acc;
}
