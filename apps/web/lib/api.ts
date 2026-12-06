// Client-side helpers for the explorer API (app/api/*), served from the same snapshot the agent uses.
// The chat itself talks to the eve agent through useEveAgent, not through this module.

// Types
export interface GraphNode {
  id: string;
  labels: string[];
  properties: Record<string, unknown>;
}

export interface GraphRelationship {
  id: string;
  type: string;
  startNodeId: string;
  endNodeId: string;
  properties: Record<string, unknown>;
}

export interface GraphData {
  nodes: GraphNode[];
  relationships: GraphRelationship[];
}

export interface Decision {
  id: string;
  decision_type: string;
  category: string;
  reasoning: string;
  reasoning_summary?: string;
  outcome?: string;
  confidence?: number;
  confidence_score?: number;
  risk_factors: string[];
  timestamp?: string;
  decision_timestamp?: string;
  made_by?: string;
  status: string;
  source_system?: string;
  target_types?: string[];
}

export interface Customer {
  id: string;
  first_name: string;
  last_name: string;
  email: string;
  risk_score: number;
  customer_since: string;
}

export interface SimilarDecision {
  decision: Decision;
  similarity_score: number;
  similarity_type: string;
}

export interface CausalChain {
  decision_id: string;
  causes: Decision[];
  effects: Decision[];
  depth: number;
}

export interface RelationshipPattern {
  from_label: string;
  rel_type: string;
  to_label: string;
  count: number;
}

export interface GraphSchema {
  node_labels: string[];
  node_counts: Record<string, number>;
  relationship_types: string[];
  relationship_counts: Record<string, number>;
  relationship_patterns: RelationshipPattern[];
  property_keys: string[];
  indexes: Array<{
    name: string;
    type: string;
    labels_or_types: string[];
    properties: string[];
    state: string;
  }>;
  ontology?: Record<string, any>;
  manifest?: Record<string, any>;
  constraints: Array<{
    name: string;
    type: string;
    labels_or_types: string[];
    properties: string[];
  }>;
}


async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.url}: HTTP ${res.status}`);
  return res.json() as Promise<T>;
}

export async function getSampleGraph(): Promise<GraphData> {
  return json(await fetch("/api/graph/sample"));
}

export async function getGraphSchema(): Promise<GraphSchema> {
  return json(await fetch("/api/graph/schema"));
}

export async function expandNode(nodeId: string, limit = 40): Promise<GraphData> {
  return json(await fetch(`/api/graph/expand?id=${encodeURIComponent(nodeId)}&limit=${limit}`));
}

export async function getRelationshipsBetween(nodeIds: string[]): Promise<GraphRelationship[]> {
  const res = await fetch("/api/graph/relationships", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ids: nodeIds }),
  });
  return (await json<{ relationships: GraphRelationship[] }>(res)).relationships;
}

export async function getDecisionTrace(
  decisionId: string,
  depth = 2,
): Promise<{ similar: SimilarDecision[]; causal: CausalChain }> {
  return json(await fetch(`/api/decisions/${encodeURIComponent(decisionId)}/trace?depth=${depth}`));
}

// Convert schema to GraphData for visualization
export function schemaToGraphData(schema: GraphSchema): GraphData {
  const nodes: GraphNode[] = [];
  const relationships: GraphRelationship[] = [];

  // Create nodes for each label
  schema.node_labels.forEach((label) => {
    nodes.push({
      id: `label_${label}`,
      labels: [label],
      properties: {
        name: label,
        count: schema.node_counts[label] || 0,
        isSchemaNode: true,
      },
    });
  });

  // Create relationships from patterns
  schema.relationship_patterns.forEach((pattern, index) => {
    relationships.push({
      id: `rel_${index}_${pattern.from_label}_${pattern.rel_type}_${pattern.to_label}`,
      type: pattern.rel_type,
      startNodeId: `label_${pattern.from_label}`,
      endNodeId: `label_${pattern.to_label}`,
      properties: {
        count: pattern.count,
        isSchemaRelationship: true,
      },
    });
  });

  return { nodes, relationships };
}

