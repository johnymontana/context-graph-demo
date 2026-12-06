// The schema drawer's model, drawn from the graph's ontology (a Neo4j Ontology Graph Spec document).
// Shared by the graph worker (ontology read back from Relate) and the page (the static file, when the
// engine hasn't been started, so opening the drawer doesn't download the whole snapshot).
import type { GraphSchema } from "./api";

export function schemaFromOntology(ontology: any, manifest: any, source: string): GraphSchema {
  const nodes = Object.entries<any>(ontology.nodes ?? {});
  const labelOf = (id: string) => {
    const n = ontology.nodes?.[id];
    return n?.labels?.identifier ?? n?.label ?? id;
  };
  const rels = Object.values<any>(ontology.relationships ?? {});
  const count = (x: any) => Number(x?.extensions?.custom?.count ?? 0);
  return {
    node_labels: nodes.map(([id]) => labelOf(id)),
    node_counts: Object.fromEntries(nodes.map(([id, n]) => [labelOf(id), count(n)])),
    relationship_patterns: rels.map((r) => ({
      from_label: labelOf(r.from.node), rel_type: r.type, to_label: labelOf(r.to.node), count: count(r),
    })),
    ontology,
    ontology_source: source,
    manifest,
  };
}

export const fetchJson = (url: string): Promise<any> => fetch(url).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
