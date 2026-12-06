// The ontology review of model-written Cypher (agent/lib/ontology.ts), without a server.
import { describe, expect, it } from "vitest";
import { ontologyIndex, reviewWithOntology } from "../agent/lib/ontology";
import type { Notification } from "../agent/lib/relate";

const unknown = (kind: "Label" | "RelationshipType" | "PropertyKey", name: string): Notification => ({
  code: `Neo.ClientNotification.Statement.Unknown${kind}Warning`,
  title: "Unknown",
  description: `The ${kind} \`${name}\` does not exist in this database.`,
  severity: "WARNING",
});

describe("ontology index", () => {
  const idx = ontologyIndex();
  it("covers the node and relationship types, with aliases", () => {
    expect(idx.labels.get("Person")?.aliases).toContain("customer");
    expect(idx.relTypes.has("FROM_ACCOUNT")).toBe(true);
    expect(idx.properties.get("status")?.map((o) => o.owner)).toContain("Account");
  });
  it("suggests by alias, case and spelling", () => {
    expect(idx.suggest("label", "Company")[0]).toBe("Organization");
    expect(idx.suggest("label", "ticket")[0]).toBe("SupportTicket");
    expect(idx.suggest("label", "decision")[0]).toBe("Decision");
    expect(idx.suggest("relType", "SENT_FROM")[0]).toBe("FROM_ACCOUNT");
    expect(idx.suggest("relType", "MADEBY")[0]).toBe("MADE_BY");
    expect(idx.suggest("property", "risk_scor")[0]).toBe("risk_score");
    expect(idx.suggest("label", "Zebra")).toEqual([]);
  });
});

describe("reviewWithOntology", () => {
  it("passes other warnings through untouched", () => {
    const n: Notification = { code: "Relate.Notification.Statement.CartesianProduct", description: "x", severity: "WARNING" };
    expect(reviewWithOntology("MATCH (a), (b) RETURN a, b", {}, [n]).warnings).toEqual([n]);
  });
  it("prefers properties of the labels in the query", () => {
    const r = reviewWithOntology("MATCH (t:Transaction) WHERE t.amout > 9000 RETURN t", {}, [unknown("PropertyKey", "amout")]);
    expect(r.warnings[0].remedy).toMatch(/`amount` \(on Transaction\)/);
  });
  it("downgrades declared names with no data yet to information", () => {
    const r = reviewWithOntology("MATCH (t:ToolCall) RETURN t", {}, [unknown("Label", "ToolCall")]);
    expect(r.warnings).toEqual([]);
    expect(r.info[0]).toMatchObject({ severity: "INFORMATION", category: "ONTOLOGY" });
  });
  it("checks literals, IN lists, parameters and map patterns against one_of", () => {
    const codes = (q: string, p: Record<string, unknown> = {}) => reviewWithOntology(q, p, []).warnings.map((w) => w.description);
    expect(codes("MATCH (d:Decision) WHERE d.decision_type = 'approve' RETURN d")).toEqual([
      "'approve' isn't a value of Decision.decision_type, so the comparison matches nothing.",
    ]);
    expect(codes("MATCH (d:Decision) WHERE d.category IN ['fraud', 'Fraud', 'aml'] RETURN d")).toHaveLength(2);
    expect(codes("MATCH (t:Transaction {status: $s}) RETURN t", { s: "flaged" })).toHaveLength(1);
    expect(codes("MATCH (t:Transaction {status: 'flagged'}) WHERE t.type <> 'trade' RETURN t")).toEqual([]);
  });
  it("only judges properties whose every owner has a one_of", () => {
    // `status` on an unbound variable: Account, Alert, Decision, ... all have one_of, so it's judged.
    expect(reviewWithOntology("MATCH (x) WHERE x.status = 'nope' RETURN x", {}, []).warnings).toHaveLength(1);
    // `name` has no one_of anywhere.
    expect(reviewWithOntology("MATCH (p:Person) WHERE p.name = 'Ann' RETURN p", {}, []).warnings).toEqual([]);
  });
  it("ignores comparisons inside comments", () => {
    expect(reviewWithOntology("// d.status = 'nope'\nMATCH (d:Decision) RETURN d", {}, []).warnings).toEqual([]);
  });
});
