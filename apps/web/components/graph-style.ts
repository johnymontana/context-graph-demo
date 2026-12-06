// Visual vocabulary for the graph panel and the entity chips in chat: one colour per label,
// readable captions, and a legend that covers every label in the data.
import type { GraphData, GraphNode } from "@/lib/api";

export const NODE_COLORS: Record<string, string> = {
  Person: "#3B82F6",
  Organization: "#EF4444",
  Account: "#22C55E",
  Transaction: "#F59E0B",
  Decision: "#8B5CF6",
  Policy: "#14B8A6",
  Employee: "#0EA5E9",
  Alert: "#EAB308",
  SupportTicket: "#6366F1",
  DecisionCommunity: "#C084FC",
  AccountCommunity: "#86EFAC",
  AgentSession: "#F97316",
  ToolCall: "#FB923C",
  GraphBuild: "#94A3B8",
};

export const LABEL_DESCRIPTIONS: Record<string, string> = {
  Person: "Customer",
  Organization: "Business customer or counterparty",
  Account: "Size = flagged-transaction influence (PageRank)",
  Transaction: "Money movement between accounts",
  Decision: "Size = PageRank over the decision graph",
  Policy: "Rule a decision applied",
  Employee: "Who made or reviewed a decision",
  Alert: "Monitoring alert",
  SupportTicket: "Customer support case",
  DecisionCommunity: "Leiden community of decisions",
  AccountCommunity: "Leiden community of accounts",
  AgentSession: "This conversation: the decisions it recorded",
  ToolCall: "A tool call the agent cited as evidence",
  GraphBuild: "How this snapshot was built (Neo4j GDS run)",
};

// Large enough that the canvas renderer's in-node captions stay readable when a graph is fitted.
export const SIZES: Record<string, number> = {
  Decision: 40, Person: 38, Organization: 38, Account: 34, Transaction: 24, Policy: 34, Employee: 30,
  Alert: 28, SupportTicket: 28, DecisionCommunity: 44, AccountCommunity: 44, AgentSession: 40, ToolCall: 26,
};

export const COMMUNITY_PALETTE = ["#2563EB", "#EA580C", "#16A34A", "#DB2777", "#7C3AED", "#CA8A04",
  "#0D9488", "#DC2626", "#475569", "#15803D", "#C2410C", "#6D28D9"];
export const RECORDED_COLOR = "#F97316";
export const HIGHLIGHT_COLOR = "#FACC15";

export const colorFor = (label: string) => NODE_COLORS[label] ?? "#64748B";

export function nodeSize(label: string, p: Record<string, unknown>): number {
  const base = SIZES[label] ?? 20;
  if (label === "Decision" && typeof p.pagerank === "number") return 30 + Math.min(p.pagerank, 3) * 10;
  if (label === "Account" && typeof p.flagged_transaction_influence === "number") return base + Math.min(p.flagged_transaction_influence, 1) * 18;
  return base;
}

export const humanize = (s: string) => {
  const t = s.replace(/_/g, " ").trim();
  return t.charAt(0).toUpperCase() + t.slice(1);
};

/** "Jessica Norris" → "Jessica N." */
const shortName = (name: string) => {
  const parts = name.trim().split(/\s+/);
  return parts.length > 1 ? `${parts[0]} ${parts[parts.length - 1][0]}.` : name;
};

const money = (v: unknown) =>
  typeof v === "number" ? `$${v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}k` : v.toFixed(0)}` : undefined;

/** The node's name as a person would say it (also used to find mentions in chat answers). */
export function displayName(n: GraphNode): string {
  const p = n.properties;
  const label = n.labels[0] ?? "";
  if (label === "Decision") return humanize(String(p.decision_type ?? "decision"));
  // Community nodes keep their number in `id`; decisions and accounts carry it as `community_id`.
  if (label === "DecisionCommunity" || label === "AccountCommunity") return `Community ${p.community_id ?? p.id ?? ""}`.trim();
  if (label === "AgentSession") return "This chat";
  if (label === "ToolCall") return humanize(String(p.name ?? "Tool call").replace(/^.*\./, ""));
  if (label === "Transaction") return String(p.transaction_id ?? "Transaction");
  return String(p.name ?? p.account_number ?? p.alert_number ?? p.ticket_number ?? p.title ?? p.id ?? label);
}

/** Graph captions: short, and decisions say who they were about ("Approval · Jessica N."). */
export function captionsFor(g: GraphData): Map<string, string> {
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const subjectOf = new Map<string, string>();
  for (const r of g.relationships) {
    if (r.type !== "ABOUT" || subjectOf.has(r.startNodeId)) continue;
    const s = byId.get(r.endNodeId);
    if (s) subjectOf.set(r.startNodeId, s.labels[0] === "Account" ? String(s.properties.account_number ?? "") : shortName(displayName(s)));
  }
  const out = new Map<string, string>();
  for (const n of g.nodes) {
    const p = n.properties;
    const label = n.labels[0] ?? "";
    let c: string;
    if (p.isSchemaNode) c = `${label} (${p.count ?? 0})`;
    else if (label === "Decision") {
      const subject = subjectOf.get(n.id);
      c = `${humanize(String(p.decision_type ?? "decision"))}${subject ? ` · ${subject}` : ""}`;
    } else if (label === "Transaction") c = [money(p.amount), p.status === "flagged" ? "⚑" : ""].filter(Boolean).join(" ") || "Txn";
    else if (label === "Person" || label === "Employee") c = shortName(displayName(n));
    // "Community" is too wide for an in-node caption: NVL would hyphenate and cut it.
    else if (label === "DecisionCommunity" || label === "AccountCommunity") c = displayName(n).replace("Community", "Cluster");
    else if (label === "Account") c = `${String(p.account_number ?? "Account")}${p.status === "frozen" ? " ❄" : ""}`;
    else c = displayName(n);
    if (p.source === "agent") c = `★ ${c}`;
    if (p.approximate === true) c = `${c} ≈`;
    out.set(n.id, c.length > 34 ? c.slice(0, 33) + "…" : c);
  }
  return out;
}
