"use client";

import { useEffect, useState } from "react";
import {
  Box,
  Button,
  CloseButton,
  Drawer,
  Heading,
  Portal,
  Text,
  VStack,
  Badge,
  Separator,
  HStack,
  Link,
  Code,
} from "@chakra-ui/react";
import dynamic from "next/dynamic";
import { getGraphSchema, schemaToGraphData, type GraphData } from "@/lib/api";

// Dynamic import for NVL to avoid SSR issues
const ContextGraphView = dynamic(
  () =>
    import("@/components/ContextGraphView").then((mod) => mod.ContextGraphView),
  { ssr: false },
);

interface SchemaDrawerProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function SchemaDrawer({ open, onOpenChange }: SchemaDrawerProps) {
  const [schemaData, setSchemaData] = useState<GraphData | null>(null);
  const [loading, setLoading] = useState(false);
  const [manifest, setManifest] = useState<Record<string, any> | null>(null);
  const [ontology, setOntology] = useState<{ version?: string; schema?: string; source?: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  // Load schema when drawer opens (and again on Retry)
  useEffect(() => {
    if (!open || schemaData) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getGraphSchema()
      .then((schema) => {
        if (cancelled) return;
        const data = schemaToGraphData(schema);
        setSchemaData(data);
        setManifest(schema.manifest ?? null);
        setOntology(schema.ontology?.schema ? { version: schema.ontology.version, schema: schema.ontology.schema, source: schema.ontology_source } : null);
      })
      .catch((e) => {
        console.error("Failed to load graph schema:", e);
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, attempt]);

  return (
    <Drawer.Root
      open={open}
      onOpenChange={(e) => onOpenChange(e.open)}
      placement="end"
      size="lg"
    >
      <Portal>
        <Drawer.Backdrop />
        <Drawer.Positioner>
          <Drawer.Content>
            <Drawer.Header borderBottomWidth="1px">
              <Drawer.Title>About Context Graph</Drawer.Title>
              <Drawer.CloseTrigger asChild>
                <CloseButton size="sm" />
              </Drawer.CloseTrigger>
            </Drawer.Header>
            <Drawer.Body>
              <VStack gap={6} align="stretch">
                {/* Overview Section */}
                <Box>
                  <Heading size="md" mb={3}>
                    Overview
                  </Heading>
                  <Text color="fg.muted" mb={3}>
                    Context Graph is an AI-powered decision tracing system
                    designed for financial institutions. It captures, stores,
                    and analyzes the reasoning behind every decision made by AI
                    agents and human operators.
                  </Text>
                  <Text color="fg.muted" mb={4}>
                    The graph is built and analysed with Neo4j Graph Data
                    Science (FastRP, KNN, Leiden, PageRank), then served to the
                    agent by an embedded Relate database inside its sandbox, so
                    every decision keeps its full context and provenance.
                  </Text>

                  {/* Neo4j Branding and Blog Link */}
                  <Box
                    p={4}
                    bg={{ base: "blue.50", _dark: "blue.900" }}
                    borderRadius="lg"
                    borderWidth="1px"
                    borderColor={{ base: "blue.200", _dark: "blue.700" }}
                  >
                    <HStack gap={3} mb={3}>
                      <Box width="36px" height="36px" flexShrink={0}>
                        <svg viewBox="0 0 100 100" width="100%" height="100%">
                          <circle cx="50" cy="50" r="48" fill="#018BFF" />
                          <g fill="white">
                            <circle cx="50" cy="30" r="8" />
                            <circle cx="30" cy="65" r="8" />
                            <circle cx="70" cy="65" r="8" />
                            <line
                              x1="50"
                              y1="38"
                              x2="33"
                              y2="58"
                              stroke="white"
                              strokeWidth="3"
                            />
                            <line
                              x1="50"
                              y1="38"
                              x2="67"
                              y2="58"
                              stroke="white"
                              strokeWidth="3"
                            />
                            <line
                              x1="38"
                              y1="65"
                              x2="62"
                              y2="65"
                              stroke="white"
                              strokeWidth="3"
                            />
                          </g>
                        </svg>
                      </Box>
                      <Box>
                        <Text
                          fontWeight="semibold"
                          color="blue.700"
                          _dark={{ color: "blue.200" }}
                        >
                          Powered by Neo4j
                        </Text>
                        <Text
                          fontSize="sm"
                          color="fg.muted"
                          _dark={{ color: "gray.400" }}
                        >
                          The graph intelligence platform
                        </Text>
                      </Box>
                    </HStack>
                    <Button
                      asChild
                      size="sm"
                      colorPalette="blue"
                      variant="outline"
                      width="full"
                    >
                      <a
                        href="https://lyonwj.com/blog/eve-relate-context-graph"
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        Read the eve and Relate Blog Post
                      </a>
                    </Button>
                    <Button
                      asChild
                      size="sm"
                      colorPalette="blue"
                      variant="outline"
                      width="full"
                      mt={2}
                    >
                      <a
                        href="https://neo4j.com/blog/genai/hands-on-with-context-graphs-and-neo4j/"
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        Read the Original Context Graph Post
                      </a>
                    </Button>
                  </Box>
                </Box>

                <Separator />

                {/* How It Works Section */}
                <Box>
                  <Heading size="md" mb={3}>
                    How It Works
                  </Heading>
                  <VStack gap={3} align="stretch">
                    <FeatureItem
                      number="1"
                      title="Ask the AI Assistant"
                      description="Use natural language to search for customers, review decisions, or analyze patterns. The AI has access to the full context graph."
                    />
                    <FeatureItem
                      number="2"
                      title="Explore the Context Graph"
                      description="Visualize entities and their relationships. Double-click nodes to expand and explore connected data. Click nodes to inspect properties."
                    />
                    <FeatureItem
                      number="3"
                      title="Trace Decisions"
                      description="Select any decision to see its full reasoning, causal chain, and similar precedents. Understand why decisions were made."
                    />
                    <FeatureItem
                      number="4"
                      title="Find Patterns"
                      description="Use graph algorithms to detect fraud patterns, find similar decisions, and identify influential precedents across the organization."
                    />
                  </VStack>
                </Box>

                <Separator />

                {/* Key Features Section */}
                <Box>
                  <Heading size="md" mb={3}>
                    Key Features
                  </Heading>
                  <HStack gap={2} flexWrap="wrap">
                    <Badge colorPalette="blue" size="lg">
                      Decision Traces
                    </Badge>
                    <Badge colorPalette="green" size="lg">
                      Causal Chains
                    </Badge>
                    <Badge colorPalette="purple" size="lg">
                      Semantic Search
                    </Badge>
                    <Badge colorPalette="orange" size="lg">
                      Graph Analytics
                    </Badge>
                    <Badge colorPalette="cyan" size="lg">
                      Fraud Detection
                    </Badge>
                    <Badge colorPalette="pink" size="lg">
                      Precedent Matching
                    </Badge>
                  </HStack>
                </Box>

                <Separator />

                {/* Provenance: how this snapshot was built */}
                {manifest && (
                  <>
                    <Box>
                      <Heading size="md" mb={3}>
                        How This Snapshot Was Built
                      </Heading>
                      <VStack align="stretch" gap={1} fontSize="sm" color="fg.muted">
                        <Text>
                          Neo4j {String(manifest.neo4j_version)} · GDS{" "}
                          {String(manifest.gds_version)} · Relate{" "}
                          {String(manifest.relate_version)}
                        </Text>
                        <Text>
                          Data seed {String(manifest.data_seed)}, anchored{" "}
                          {String(manifest.data_anchor_date).slice(0, 10)} ·
                          embeddings {String(manifest.embeddings?.model ?? "")}
                        </Text>
                        <Text>
                          Built {String(manifest.built_at).slice(0, 19).replace("T", " ")} UTC ·
                          store {String(manifest.store_sha256).slice(0, 12)}
                        </Text>
                        {ontology && (
                          <Text>
                            Ontology:{" "}
                            <Link href="https://neo4j.com/docs/ontology-graph-spec/" target="_blank" rel="noopener" color="blue.500">
                              Neo4j Ontology Graph Spec {ontology.schema?.match(/\/(\d+\.\d+\.\d+)\//)?.[1] ?? ""}
                            </Link>{" "}
                            · version {ontology.version} · stored in the graph, read with <Code fontSize="xs">{ontology.source}</Code> ·{" "}
                            <Link href="/graph/ontology.json" target="_blank" color="blue.500">JSON</Link>
                          </Text>
                        )}
                        <Text fontSize="xs" color="fg.muted">
                          Decisions the agent records are written to its own sandbox
                          copy; they get approximate (inductive) FastRP embeddings and
                          communities, marked ≈ in the graph.
                        </Text>
                      </VStack>
                    </Box>
                    <Separator />
                  </>
                )}

                {/* Graph Schema Section */}
                <Box>
                  <Heading size="md" mb={3}>
                    Graph Schema
                  </Heading>
                  <Text color="fg.muted" mb={4}>
                    Drawn from the graph&apos;s ontology, a Neo4j Ontology Graph Spec
                    document stored in Relate: every node type and relationship
                    pattern, including the ones the agent writes when it records a
                    decision (count 0 until it does). The agent reads the same
                    document with get_schema before writing Cypher.
                  </Text>
                  <Box
                    h="350px"
                    borderRadius="md"
                    borderWidth="1px"
                    borderColor="border.default"
                    overflow="hidden"
                    bg="bg.subtle"
                  >
                    {loading ? (
                      <Box
                        h="100%"
                        display="flex"
                        alignItems="center"
                        justifyContent="center"
                      >
                        <Text color="fg.muted">Loading schema...</Text>
                      </Box>
                    ) : schemaData ? (
                      <ContextGraphView
                        graphData={schemaData}
                        height="100%"
                        showLegend={false}
                      />
                    ) : (
                      <VStack h="100%" justify="center" gap={2} p={4}>
                        <Text color="fg.muted" textAlign="center">
                          Failed to load the schema.
                        </Text>
                        {error && (
                          <Text fontSize="xs" color="fg.muted" textAlign="center" lineClamp={3}>
                            {error}
                          </Text>
                        )}
                        <Button size="sm" variant="outline" onClick={() => setAttempt((a) => a + 1)}>
                          Retry
                        </Button>
                      </VStack>
                    )}
                  </Box>
                </Box>

                <Separator />

                {/* Entity Types Section */}
                <Box>
                  <Heading size="md" mb={3}>
                    Entity Types
                  </Heading>
                  <VStack gap={2} align="stretch">
                    <EntityType
                      name="Decision"
                      color="purple"
                      description="AI and human decisions with full reasoning traces"
                    />
                    <EntityType
                      name="Person"
                      color="blue"
                      description="Customers and individuals in the system"
                    />
                    <EntityType
                      name="Account"
                      color="green"
                      description="Financial accounts owned by persons or organizations"
                    />
                    <EntityType
                      name="Transaction"
                      color="orange"
                      description="Financial transactions between accounts"
                    />
                    <EntityType
                      name="Organization"
                      color="red"
                      description="Companies, employers, and counterparties"
                    />
                    <EntityType
                      name="Alert"
                      color="yellow"
                      description="Fraud alerts and compliance notifications"
                    />
                    <EntityType
                      name="SupportTicket"
                      color="cyan"
                      description="Customer support tickets and inquiries"
                    />
                    <EntityType
                      name="Policy"
                      color="teal"
                      description="Business rules and compliance policies"
                    />
                    <EntityType
                      name="Employee"
                      color="blue"
                      description="Internal staff who make or review decisions"
                    />
                  </VStack>
                </Box>
              </VStack>
            </Drawer.Body>
          </Drawer.Content>
        </Drawer.Positioner>
      </Portal>
    </Drawer.Root>
  );
}

function FeatureItem({
  number,
  title,
  description,
}: {
  number: string;
  title: string;
  description: string;
}) {
  return (
    <HStack gap={3} align="flex-start">
      <Box
        w="24px"
        h="24px"
        borderRadius="full"
        bg="brand.500"
        color="white"
        display="flex"
        alignItems="center"
        justifyContent="center"
        fontSize="sm"
        fontWeight="bold"
        flexShrink={0}
      >
        {number}
      </Box>
      <Box>
        <Text fontWeight="medium">{title}</Text>
        <Text fontSize="sm" color="fg.muted">
          {description}
        </Text>
      </Box>
    </HStack>
  );
}

function EntityType({
  name,
  color,
  description,
}: {
  name: string;
  color: string;
  description: string;
}) {
  return (
    <HStack gap={3}>
      <Badge
        colorPalette={color}
        size="sm"
        minW="100px"
        justifyContent="center"
      >
        {name}
      </Badge>
      <Text fontSize="sm" color="fg.muted">
        {description}
      </Text>
    </HStack>
  );
}
