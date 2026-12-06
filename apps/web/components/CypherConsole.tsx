"use client";

// "Run it yourself": a Cypher console over the same graph, answered by Relate (WASM) in this
// browser tab. Read-only, profiled, with the plan and notifications; results can be sent to the
// graph panel.

import { useCallback, useEffect, useState } from "react";
import { Badge, Box, Button, Flex, HStack, Table, Text, Textarea, VStack } from "@chakra-ui/react";
import { LuPlay, LuShare2 } from "react-icons/lu";
import { type ConsoleResult, runCypher, startGraphEngine, useGraphEngineStatus } from "@/lib/graph-engine";
import type { GraphData } from "@/lib/api";
import { QueryCard } from "./QueryInspector";

export type ConsoleSeed = { statement: string; params?: Record<string, unknown>; seq: number };

const EXAMPLES = [
  { label: "Money cycles", q: "MATCH p = TRAIL (a:Account)(()<-[:FROM_ACCOUNT]-(:Transaction)-[:TO_ACCOUNT]->()){2,4}(a)\nRETURN [n IN nodes(p) WHERE n:Account | n.account_number] AS ring, length(p) AS hops\nLIMIT 10" },
  { label: "Path to a frozen account", q: "MATCH (p:Person {name: 'Jessica Norris'})\nMATCH path = ANY SHORTEST (p)-[:OWNS|FROM_ACCOUNT|TO_ACCOUNT]-{1,10}(f:Account {status: 'frozen'})\nRETURN path ORDER BY length(path) LIMIT 3" },
  { label: "Most influential decisions", q: "MATCH (d:Decision)\nRETURN d.decision_type AS type, d.category AS category, round(d.pagerank, 3) AS pagerank\nORDER BY pagerank DESC LIMIT 10" },
  { label: "Ontology (Neo4j spec)", q: "// The graph's ontology, a Neo4j Ontology Graph Spec 1.1.0 document stored in Relate\nCALL db.ontology.get() YIELD ontology\nRETURN ontology" },
  { label: "Typo (see the fix)", q: "MATCH (c:Custmer)-[:OWNS]->(a:Account)\nRETURN c.nme, a.account_number LIMIT 5" },
];

const cell = (v: unknown) => {
  if (v && typeof v === "object") {
    const o = v as Record<string, any>;
    if (o.elementId && o.labels) return `(${o.labels[0]} ${o.properties?.name ?? o.properties?.account_number ?? o.properties?.decision_type ?? ""})`;
    if (o.elementId && o.type) return `[:${o.type}]`;
    return JSON.stringify(v).slice(0, 160);
  }
  return String(v ?? "null");
};

export function CypherConsole({ seed, onShowGraph }: { seed: ConsoleSeed | null; onShowGraph: (g: GraphData) => void }) {
  const engine = useGraphEngineStatus();
  const [text, setText] = useState(EXAMPLES[0].q);
  const [params, setParams] = useState("{}");
  const [result, setResult] = useState<ConsoleResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // A seeded query (from "Run it yourself") replaces the editor content.
  const [seenSeq, setSeenSeq] = useState(0);
  if (seed && seed.seq !== seenSeq) {
    setSeenSeq(seed.seq);
    setText(seed.statement);
    setParams(JSON.stringify(seed.params ?? {}, null, 2));
    setResult(null);
  }

  const run = useCallback(async (statement = text) => {
    setRunning(true);
    setError(null);
    try {
      const p = params.trim() ? JSON.parse(params) : {};
      setResult(await runCypher(statement, p));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }, [text, params]);

  useEffect(() => {
    if (seed && engine.state === "idle") startGraphEngine();
    if (seed && engine.state === "ready") void run(seed.statement);
    // Run once per seed, when the engine is ready.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed?.seq, engine.state]);

  return (
    <VStack align="stretch" gap={3} p={4}>
      <Box>
        <Text fontWeight="semibold">Cypher console</Text>
        <Text fontSize="xs" color="fg.muted">Runs on Relate (WebAssembly) in this tab: read-only, profiled, free.</Text>
      </Box>
      <HStack gap={1} flexWrap="wrap">
        {EXAMPLES.map((e) => <Button key={e.label} size="2xs" variant="outline" onClick={() => { setText(e.q); setParams("{}"); }}>{e.label}</Button>)}
      </HStack>
      <Textarea value={text} onChange={(e) => setText(e.target.value)} fontFamily="mono" fontSize="xs" rows={7} spellCheck={false}
        aria-label="Cypher query"
        onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && engine.state === "ready") { e.preventDefault(); void run(); } }} />
      <Flex gap={2} align="start">
        <Textarea value={params} onChange={(e) => setParams(e.target.value)} fontFamily="mono" fontSize="2xs" rows={2} flex={1}
          aria-label="Query parameters (JSON)" placeholder='Parameters as JSON, e.g. {"name": "Jessica Norris"}' spellCheck={false} />
        {engine.state === "idle" ? (
          <Button size="sm" colorPalette="brand" onClick={startGraphEngine} title="Downloads the graph and loads it in this tab">
            <LuPlay /> Load graph
          </Button>
        ) : (
          <Button size="sm" colorPalette="brand" onClick={() => void run()} loading={running} disabled={engine.state !== "ready"}>
            <LuPlay /> Run
          </Button>
        )}
      </Flex>
      <Text fontSize="2xs" color="fg.subtle">⌘/Ctrl + Enter to run</Text>
      {error && <Text fontSize="xs" color="red.500">{error}</Text>}
      {result && (
        <VStack align="stretch" gap={3}>
          <HStack gap={2}>
            <Badge colorPalette="purple">{result.inspect.engineMs != null ? `${result.inspect.engineMs.toFixed(2)} ms in your browser` : "ran in your browser"}</Badge>
            <Badge variant="subtle">{result.inspect.rows} rows{result.truncated ? " (first 200 shown)" : ""}</Badge>
            {result.graph.nodes.length > 0 && (
              <Button size="2xs" variant="outline" ml="auto" onClick={() => onShowGraph(result.graph)}><LuShare2 /> Show in graph</Button>
            )}
          </HStack>
          {result.rows.length === 1 && result.columns.length === 1 && typeof result.rows[0][result.columns[0]] === "string" &&
          String(result.rows[0][result.columns[0]]).length > 160 ? (
            <Box as="pre" overflow="auto" maxH="360px" p={3} fontSize="2xs" fontFamily="mono" whiteSpace="pre-wrap"
              borderWidth="1px" borderColor="border.default" borderRadius="md" bg="bg.subtle">
              {String(result.rows[0][result.columns[0]])}
            </Box>
          ) : result.rows.length > 0 && (
            <Box overflow="auto" maxH="260px" borderWidth="1px" borderColor="border.default" borderRadius="md">
              <Table.Root size="sm" stickyHeader>
                <Table.Header><Table.Row>{result.columns.map((c) => <Table.ColumnHeader key={c} fontSize="2xs">{c}</Table.ColumnHeader>)}</Table.Row></Table.Header>
                <Table.Body>
                  {result.rows.map((r, i) => (
                    <Table.Row key={i}>{result.columns.map((c) => <Table.Cell key={c} fontSize="2xs" fontFamily="mono" maxW="260px" truncate>{cell(r[c])}</Table.Cell>)}</Table.Row>
                  ))}
                </Table.Body>
              </Table.Root>
            </Box>
          )}
          <QueryCard q={result.inspect} defaultOpen={result.inspect.notifications.length > 0 || !!result.inspect.error} />
        </VStack>
      )}
    </VStack>
  );
}
