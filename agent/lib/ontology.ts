// The graph's ontology (a Neo4j Ontology Graph Spec document; finalize stores it in the snapshot and bundles
// it here) used to review model-written Cypher before it runs:
//  - Relate's EXPLAIN reports unknown labels, relationship types and property keys (against the data). For
//    each, suggest the name the ontology has (aliases, spelling) with its description; and drop the warning
//    when the ontology declares the name but the data doesn't have it yet (what the agent writes).
//  - Comparisons with a value outside a property's `one_of` ("status = 'Frozen'") silently match nothing;
//    flag them with the allowed values.
import type { Notification } from "./relate";
import { ONTOLOGY } from "./snapshot.generated";

type SpecProperty = { type?: string; description?: string; one_of?: string[]; pattern?: string };
type SpecNode = { label?: string; labels?: { identifier?: string }; description?: string; aliases?: string[]; properties?: Record<string, SpecProperty> };
type SpecRelationship = { type: string; from: { node: string }; to: { node: string }; description?: string; aliases?: string[]; properties?: Record<string, SpecProperty> };
export type SpecDocument = { nodes?: Record<string, SpecNode>; relationships?: Record<string, SpecRelationship> };

type Named = { name: string; description?: string; aliases: string[] };
type PropertyOwner = { owner: string; property: SpecProperty };

export class OntologyIndex {
  readonly labels = new Map<string, Named>();
  readonly relTypes = new Map<string, Named>();
  /** property name -> every node label / relationship type that declares it */
  readonly properties = new Map<string, PropertyOwner[]>();

  constructor(doc: SpecDocument) {
    for (const [id, n] of Object.entries(doc.nodes ?? {})) {
      const label = n.labels?.identifier ?? n.label ?? id;
      this.labels.set(label, { name: label, description: n.description, aliases: n.aliases ?? [] });
      for (const [p, spec] of Object.entries(n.properties ?? {})) this.addProperty(p, label, spec);
    }
    for (const r of Object.values(doc.relationships ?? {})) {
      const known = this.relTypes.get(r.type);
      this.relTypes.set(r.type, {
        name: r.type,
        description: known?.description ?? r.description,
        aliases: [...new Set([...(known?.aliases ?? []), ...(r.aliases ?? [])])],
      });
      for (const [p, spec] of Object.entries(r.properties ?? {})) this.addProperty(p, r.type, spec);
    }
  }

  private addProperty(name: string, owner: string, property: SpecProperty) {
    const list = this.properties.get(name) ?? [];
    if (!list.some((o) => o.owner === owner)) list.push({ owner, property });
    this.properties.set(name, list);
  }

  /** Best matches for an unknown name: an alias, the same name in another case, then close spellings. */
  suggest(kind: "label" | "relType" | "property", name: string, near: string[] = []): string[] {
    const pool: Named[] = kind === "label" ? [...this.labels.values()]
      : kind === "relType" ? [...this.relTypes.values()]
      : [...this.properties.keys()].map((p) => ({ name: p, aliases: [] }));
    const key = norm(name);
    const scored = pool.map((c) => {
      const exact = norm(c.name) === key;
      const alias = c.aliases.some((a) => norm(a) === key);
      const d = Math.min(distance(norm(c.name), key), ...c.aliases.map((a) => distance(norm(a), key)));
      const contains = key.length > 3 && (norm(c.name).includes(key) || key.includes(norm(c.name)));
      return { c, score: exact ? 0 : alias ? 0.5 : contains ? 1.5 : d };
    });
    const limit = Math.max(2, Math.floor(key.length / 3));
    const bias = (n: string) => (near.includes(n) ? -0.25 : 0);
    return scored
      .filter((s) => s.score <= limit)
      .sort((a, b) => a.score + bias(a.c.name) - (b.score + bias(b.c.name)) || a.c.name.localeCompare(b.c.name))
      .slice(0, 3)
      .map((s) => s.c.name);
  }

  describe(kind: "label" | "relType", name: string): string {
    const n = (kind === "label" ? this.labels : this.relTypes).get(name);
    return n?.description ? `${name}: ${n.description}` : name;
  }
}

const norm = (s: string) => s.toLowerCase().replace(/[\s_`-]+/g, "");

function distance(a: string, b: string): number {
  const dp = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = dp[j];
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = tmp;
    }
  }
  return dp[b.length];
}

let bundled: OntologyIndex | undefined;
export const ontologyIndex = () => (bundled ??= new OntologyIndex(ONTOLOGY as SpecDocument));

const UNKNOWN = {
  "Neo.ClientNotification.Statement.UnknownLabelWarning": "label",
  "Neo.ClientNotification.Statement.UnknownRelationshipTypeWarning": "relType",
  "Neo.ClientNotification.Statement.UnknownPropertyKeyWarning": "property",
} as const;

export type OntologyReview = {
  /** Warnings that should go back to the model: Relate's (with ontology remedies) plus the ontology's own. */
  warnings: Notification[];
  /** Relate warnings the ontology answers (declared names with no data yet), kept as information. */
  info: Notification[];
};

/** Reviews a model-written statement against the ontology, given Relate's EXPLAIN notifications. */
export function reviewWithOntology(
  cypher: string,
  parameters: Record<string, unknown>,
  notifications: Notification[],
  index: OntologyIndex = ontologyIndex(),
): OntologyReview {
  const code = cypher.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "");
  const vars = variableLabels(code);
  const queryLabels = [...new Set([...vars.values()])];
  const warnings: Notification[] = [];
  const info: Notification[] = [];

  for (const n of notifications) {
    if (n.severity !== "WARNING") continue;
    const kind = UNKNOWN[n.code as keyof typeof UNKNOWN];
    const name = kind ? /`([^`]+)`/.exec(n.description)?.[1] : undefined;
    if (!kind || !name) {
      warnings.push(n);
      continue;
    }
    const declared = kind === "label" ? index.labels.has(name) : kind === "relType" ? index.relTypes.has(name) : index.properties.has(name);
    if (declared) {
      info.push({
        ...n,
        severity: "INFORMATION",
        category: "ONTOLOGY",
        remedy: `The ontology declares \`${name}\` (the agent writes it when it records a decision); the graph has no data for it yet, so expect no rows.`,
      });
      continue;
    }
    const near = kind === "property" ? queryLabels.flatMap((l) => [...index.properties].filter(([, o]) => o.some((x) => x.owner === l)).map(([p]) => p)) : [];
    const hits = index.suggest(kind, name, near);
    const what = kind === "label" ? "label" : kind === "relType" ? "relationship type" : "property";
    const remedy = hits.length
      ? `Ontology: use ${hits.map((h) => (kind === "property" ? `\`${h}\` (on ${owners(index, h)})` : index.describe(kind, h))).join("; or ")}.`
      : `Ontology: no ${what} like \`${name}\`; call get_schema for the names.`;
    warnings.push({ ...n, remedy: [n.remedy, remedy].filter(Boolean).join(" ") });
  }

  for (const c of comparisons(code, parameters)) {
    const owners = index.properties.get(c.property) ?? [];
    const scoped = c.owner ? owners.filter((o) => o.owner === c.owner) : owners;
    if (!scoped.length || scoped.some((o) => !o.property.one_of?.length)) continue; // nothing to judge by
    const allowed = [...new Set(scoped.flatMap((o) => o.property.one_of ?? []))].sort();
    for (const value of c.values) {
      if (allowed.includes(value)) continue;
      const fix = allowed.find((a) => a.toLowerCase() === value.toLowerCase());
      const where = c.owner ? `${c.owner}.${c.property}` : c.property;
      warnings.push({
        code: "Ontology.ValueNotInOneOf",
        title: "Value not in the ontology",
        description: `'${value}' isn't a value of ${where}, so the comparison matches nothing.`,
        severity: "WARNING",
        category: "ONTOLOGY",
        remedy: fix ? `Use '${fix}' (values are case-sensitive).` : `Use one of: ${allowed.map((a) => `'${a}'`).join(", ")}.`,
      });
    }
  }
  return { warnings, info };
}

const owners = (index: OntologyIndex, p: string) => (index.properties.get(p) ?? []).map((o) => o.owner).slice(0, 4).join(", ");

/** variable -> first label, from node and relationship patterns: (d:Decision), [r:CAUSED]. */
function variableLabels(code: string): Map<string, string> {
  const out = new Map<string, string>();
  for (const m of code.matchAll(/[([]\s*([A-Za-z_]\w*)\s*:\s*`?([A-Za-z_]\w*)`?/g)) if (!out.has(m[1])) out.set(m[1], m[2]);
  return out;
}

type Comparison = { owner?: string; property: string; values: string[] };

/** String comparisons with a property: v.p = 'x' / <> / IN [...], v.p = $param, and {p: 'x'} in patterns. */
function comparisons(code: string, parameters: Record<string, unknown>): Comparison[] {
  const vars = variableLabels(code);
  const out: Comparison[] = [];
  const valuesOf = (raw: string): string[] => {
    const t = raw.trim();
    if (t.startsWith("$")) {
      const v = parameters[t.slice(1)];
      return typeof v === "string" ? [v] : Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
    }
    return [...t.matchAll(/'((?:\\.|[^'\\])*)'|"((?:\\.|[^"\\])*)"/g)].map((m) => m[1] ?? m[2]);
  };
  const literal = String.raw`(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|\$\w+)`;
  for (const m of code.matchAll(new RegExp(String.raw`\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\s*(?:=|<>)\s*(${literal})`, "g"))) {
    out.push({ owner: vars.get(m[1]), property: m[2], values: valuesOf(m[3]) });
  }
  for (const m of code.matchAll(new RegExp(String.raw`\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\s+IN\s+(\[[^\]]*\]|\$\w+)`, "gi"))) {
    out.push({ owner: vars.get(m[1]), property: m[2], values: valuesOf(m[3]) });
  }
  for (const m of code.matchAll(/[([]\s*\w*\s*:\s*`?([A-Za-z_]\w*)`?[^{)\]]*\{([^}]*)\}/g)) {
    for (const kv of m[2].matchAll(new RegExp(String.raw`([A-Za-z_]\w*)\s*:\s*(${literal})`, "g"))) {
      out.push({ owner: m[1], property: kv[1], values: valuesOf(kv[2]) });
    }
  }
  return out.filter((c) => c.values.length);
}
