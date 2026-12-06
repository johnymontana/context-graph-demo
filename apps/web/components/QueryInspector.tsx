"use client";

// How Relate answered: the Cypher each tool call ran, its parameters, the executed plan tree,
// engine time, and the engine's notifications with their suggested fixes. For model-written Cypher
// (execute_cypher) it shows the repair loop: query → EXPLAIN warning → corrected query.

import { Fragment, useState } from "react";
import { Badge, Box, Button, Code, Collapsible, Flex, HStack, Text, VStack } from "@chakra-ui/react";
import { LuChevronDown, LuChevronRight, LuPlay, LuTriangleAlert, LuWrench } from "react-icons/lu";
import type { PlanNode, QueryLogEntry } from "../../../agent/lib/inspect";

export type InspectorTarget = {
  title: string;
  toolName?: string;
  queries: QueryLogEntry[];
  /** For execute_cypher: the attempts in this turn, in order, to show the repair loop. */
  attempts?: { input: { query?: string }; status?: string; queries: QueryLogEntry[] }[];
};

const KEYWORDS = /\b(MATCH|OPTIONAL|WHERE|WITH|RETURN|ORDER BY|LIMIT|SKIP|UNWIND|CALL|YIELD|SEARCH|IN|COMBINE|USING|WRRF|VECTOR|FULLTEXT|INDEX|FOR|SCORE AS|AS|AND|OR|NOT|DISTINCT|COLLECT|COUNT|EXISTS|TRAIL|ANY SHORTEST|SHORTEST|PROFILE|EXPLAIN|CYPHER|MERGE|CREATE|SET|UNION|CASE|WHEN|THEN|ELSE|END|IS NULL|IS NOT NULL|LET|FILTER)\b/g;

export function CypherCode({ text, maxH = "260px" }: { text: string; maxH?: string }) {
  const parts: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(KEYWORDS)) {
    if (m.index! > last) parts.push(text.slice(last, m.index));
    parts.push(<Text as="span" key={m.index} color="purple.500" _dark={{ color: "purple.300" }} fontWeight="semibold">{m[0]}</Text>);
    last = m.index! + m[0].length;
  }
  parts.push(text.slice(last));
  return (
    <Box as="pre" fontFamily="mono" fontSize="xs" bg="bg.subtle" p={3} borderRadius="md" overflow="auto" maxH={maxH}
      whiteSpace="pre" borderWidth="1px" borderColor="border.default">
      {parts}
    </Box>
  );
}

const ms = (v?: number | null) => (typeof v === "number" ? (v < 1 ? `${v.toFixed(2)} ms` : `${v.toFixed(1)} ms`) : "—");

function PlanTree({ node, depth = 0 }: { node: PlanNode; depth?: number }) {
  return (
    <>
      <Flex fontSize="xs" fontFamily="mono" gap={2} pl={depth * 3} py={0.5} borderBottomWidth="1px" borderColor="border.subtle" align="baseline">
        <Text color="fg.subtle">{depth ? "└" : "●"}</Text>
        <Text fontWeight="semibold" flexShrink={0}>{node.op}</Text>
        <Text color="fg.muted" lineClamp={1} flex={1} title={node.details}>{node.details}</Text>
        {node.rows != null && <Text color="fg.muted" flexShrink={0}>{node.rows} rows</Text>}
        {node.estRows != null && node.rows == null && <Text color="fg.subtle" flexShrink={0}>est {Math.round(node.estRows)}</Text>}
        {node.dbHits != null && node.dbHits > 0 && <Text color="fg.subtle" flexShrink={0}>{node.dbHits} hits</Text>}
        {node.ms != null && <Text color="fg.muted" flexShrink={0} minW="64px" textAlign="right">{ms(node.ms)}</Text>}
      </Flex>
      {node.children.map((c, i) => <PlanTree key={i} node={c} depth={depth + 1} />)}
    </>
  );
}

function Notifications({ list }: { list: QueryLogEntry["notifications"] }) {
  if (!list.length) return null;
  return (
    <VStack align="stretch" gap={1.5}>
      {list.map((n, i) => (
        <Box key={i} p={2} borderRadius="md" borderWidth="1px"
          borderColor={n.severity === "WARNING" ? "orange.300" : "border.default"}
          bg={n.severity === "WARNING" ? { base: "orange.50", _dark: "orange.950" } : "bg.subtle"}>
          <HStack gap={1.5} mb={0.5}>
            <LuTriangleAlert size={12} />
            <Text fontSize="xs" fontWeight="semibold">{n.title ?? n.code}</Text>
            <Badge size="xs" variant="outline">{n.category ?? n.severity}</Badge>
          </HStack>
          <Text fontSize="xs">{n.description}</Text>
          {n.remedy && <HStack align="start" gap={1.5} mt={1} color="fg.muted"><LuWrench size={12} style={{ marginTop: 3 }} /><Text fontSize="xs">{n.remedy}</Text></HStack>}
        </Box>
      ))}
    </VStack>
  );
}

const runnableParams = (p: Record<string, unknown>) => !Object.values(p).some((v) => typeof v === "string" && v.startsWith("[vector:"));

export function QueryCard({ q, onRun, defaultOpen = false }: { q: QueryLogEntry; onRun?: (statement: string, params: Record<string, unknown>) => void; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const firstLine = q.statement.split("\n").find((l) => l.trim()) ?? "";
  return (
    <Box borderWidth="1px" borderColor={q.error ? "red.300" : "border.default"} borderRadius="lg" overflow="hidden">
      <Flex px={3} py={2} gap={2} align="center" cursor="pointer" onClick={() => setOpen((o) => !o)} bg="bg.surface" _hover={{ bg: "bg.subtle" }}>
        {open ? <LuChevronDown /> : <LuChevronRight />}
        <Text fontSize="xs" fontFamily="mono" flex={1} lineClamp={1}>{firstLine.trim()}</Text>
        {q.notifications.some((n) => n.severity === "WARNING") && <Badge size="xs" colorPalette="orange">warning</Badge>}
        {q.error && <Badge size="xs" colorPalette="red">{q.error.code}</Badge>}
        <Badge size="xs" variant="subtle">{q.rows} rows</Badge>
        <Badge size="xs" colorPalette="purple" title="Engine time reported by Relate">{ms(q.engineMs)}</Badge>
      </Flex>
      {open && (
        <VStack align="stretch" gap={3} p={3} borderTopWidth="1px" borderColor="border.default">
          <HStack gap={2} flexWrap="wrap">
            <Badge size="xs" variant="outline">{q.server === "browser" ? "Relate WASM · your browser" : q.server === "read-only" ? "Relate · read-only server" : "Relate · sandbox"}</Badge>
            <Badge size="xs" variant="outline">{q.mode.toUpperCase()}</Badge>
            {q.roundTripMs != null && q.server !== "browser" && <Text fontSize="2xs" color="fg.muted">round trip {ms(q.roundTripMs)}</Text>}
            {onRun && runnableParams(q.parameters) && (
              <Button size="2xs" variant="outline" ml="auto" onClick={() => onRun(q.statement, q.parameters)}><LuPlay /> Run it yourself</Button>
            )}
          </HStack>
          <CypherCode text={q.statement} />
          {Object.keys(q.parameters).length > 0 && (
            <Box>
              <Text fontSize="2xs" color="fg.muted" fontWeight="semibold" mb={1}>PARAMETERS</Text>
              <Code display="block" whiteSpace="pre-wrap" fontSize="2xs" p={2} borderRadius="md" maxH="120px" overflow="auto">{JSON.stringify(q.parameters, null, 2)}</Code>
            </Box>
          )}
          {q.error && <Text fontSize="xs" color="red.600" _dark={{ color: "red.300" }}>{q.error.message}</Text>}
          <Notifications list={q.notifications} />
          {q.plan && (
            <Box>
              <Text fontSize="2xs" color="fg.muted" fontWeight="semibold" mb={1}>{q.mode === "profile" ? "EXECUTED PLAN (PROFILE)" : "PLAN"}</Text>
              <Box borderWidth="1px" borderColor="border.default" borderRadius="md" px={2} py={1} overflowX="auto"><PlanTree node={q.plan} /></Box>
            </Box>
          )}
        </VStack>
      )}
    </Box>
  );
}

export function QueryInspector({ target, onRun }: { target: InspectorTarget | null; onRun: (statement: string, params: Record<string, unknown>) => void }) {
  if (!target) {
    return (
      <Box p={6} textAlign="center">
        <Text fontSize="sm" color="fg.muted">Click <b>Show query</b> on any step of an answer to see the Cypher it ran, Relate&apos;s plan, engine time and suggestions.</Text>
      </Box>
    );
  }
  const total = target.queries.reduce((s, q) => s + (q.engineMs ?? 0), 0);
  return (
    <VStack align="stretch" gap={3} p={4}>
      <Box>
        <Text fontWeight="semibold">{target.title}</Text>
        <Text fontSize="xs" color="fg.muted">
          {target.queries.length} statement{target.queries.length === 1 ? "" : "s"} · {ms(total)} in the engine · plans are from PROFILE, recorded as the tool ran
        </Text>
      </Box>
      {target.attempts && target.attempts.length > 1 && <RepairLoop attempts={target.attempts} onRun={onRun} />}
      {!target.attempts?.length || target.attempts.length < 2
        ? target.queries.map((q, i) => <QueryCard key={i} q={q} onRun={onRun} defaultOpen={target.queries.length <= 2} />)
        : null}
      {target.toolName === "find_precedents" && (
        <Text fontSize="xs" color="fg.muted">
          Vector search in Relate is an exact scan over the index (no approximate recall loss). The fusion of the three ranked lists happens
          inside the engine with <Code fontSize="2xs">COMBINE … USING WRRF</Code> (hybrid-search preview).
        </Text>
      )}
    </VStack>
  );
}

function RepairLoop({ attempts, onRun }: { attempts: NonNullable<InspectorTarget["attempts"]>; onRun: (s: string, p: Record<string, unknown>) => void }) {
  return (
    <VStack align="stretch" gap={2}>
      <Text fontSize="xs" fontWeight="semibold" color="fg.muted">REPAIR LOOP: the model wrote Cypher, Relate&apos;s EXPLAIN and the graph&apos;s ontology flagged it, the model fixed it</Text>
      {attempts.map((a, i) => (
        <Fragment key={i}>
          <Box borderLeftWidth="3px" borderColor={a.status === "ok" ? "green.400" : "orange.400"} pl={3}>
            <HStack mb={1}>
              <Badge size="xs" colorPalette={a.status === "ok" ? "green" : "orange"}>Attempt {i + 1}: {a.status ?? "…"}</Badge>
            </HStack>
            <VStack align="stretch" gap={2}>
              {a.queries.map((q, j) => <QueryCard key={j} q={q} onRun={onRun} defaultOpen={q.notifications.length > 0} />)}
            </VStack>
          </Box>
        </Fragment>
      ))}
    </VStack>
  );
}

export function Collapsed({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Collapsible.Root>
      <Collapsible.Trigger asChild><Button size="2xs" variant="ghost">{title}</Button></Collapsible.Trigger>
      <Collapsible.Content>{children}</Collapsible.Content>
    </Collapsible.Root>
  );
}
