"use client";

// The chat, driven by the eve agent through useEveAgent. Tool calls stream in as activity rows,
// each tool's `graph` payload feeds the graph panel, record_decision asks for approval inline, and
// the selected graph node rides along with every turn as clientContext.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Accordion,
  Badge,
  Box,
  Button,
  Code,
  Flex,
  HStack,
  IconButton,
  Spinner,
  Table,
  Text,
  Textarea,
  VStack,
} from "@chakra-ui/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useEveAgent, type EveMessage, type EveMessagePart, type EveToolPart } from "eve/react";
import { openInteractions } from "eve/events";
import { InlineGraph } from "./ContextGraphView";
import type { Decision, GraphData, GraphNode } from "@/lib/api";

export interface ChatInterfaceProps {
  sessionId?: string;
  selectedNode?: GraphNode | null;
  onDecisionSelect: (decision: Decision) => void;
  onGraphUpdate: (data: GraphData) => void;
}

const SUGGESTIONS = [
  "Should we approve a credit limit increase for Jessica Norris? She's requesting a $25,000 limit increase.",
  "Search for customer John Walsh",
  "A customer wants to make a $15,000 wire transfer. What policies apply and are there similar past decisions?",
  "We need to override the trading limit for Katherine Miller. Find precedents for similar exceptions.",
  "Which accounts share an unusually high share of transactions, and are any of them flagged?",
];

type ToolOutput = { result?: unknown; graph?: GraphData };

function graphOf(part: EveToolPart): GraphData | null {
  const out = part.output as ToolOutput | undefined;
  return out?.graph && Array.isArray(out.graph.nodes) && out.graph.nodes.length > 0 ? out.graph : null;
}

/** Merges graphs by id, later payloads winning (they carry the freshest properties). */
export function mergeGraphs(graphs: GraphData[]): GraphData {
  const nodes = new Map<string, GraphData["nodes"][number]>();
  const rels = new Map<string, GraphData["relationships"][number]>();
  for (const g of graphs) {
    g.nodes.forEach((n) => nodes.set(n.id, n));
    g.relationships.forEach((r) => rels.set(r.id, r));
  }
  return {
    nodes: [...nodes.values()],
    relationships: [...rels.values()].filter((r) => nodes.has(r.startNodeId) && nodes.has(r.endNodeId)),
  };
}

const toolParts = (m: EveMessage) =>
  m.parts.filter((p): p is EveToolPart => p.type === "tool" && !p.hidden && p.kind !== "control");

export function ChatInterface({ sessionId, selectedNode, onDecisionSelect, onGraphUpdate }: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const selectedRef = useRef<GraphNode | null | undefined>(selectedNode);
  selectedRef.current = selectedNode;

  const agent = useEveAgent({
    ...(sessionId ? { initialSession: { sessionId, streamIndex: 0 }, resume: true } : {}),
    prepareSend: (turn) => {
      const n = selectedRef.current;
      if (!n || turn.answers) return turn;
      const p = n.properties;
      return {
        ...turn,
        clientContext: {
          selected_graph_node: {
            element_id: n.id,
            labels: n.labels,
            id: String(p.id ?? ""),
            name: String(p.name ?? p.account_number ?? p.decision_type ?? ""),
          },
        },
      };
    },
    onSessionChange: (s) => {
      // Give the conversation its own URL without remounting (Next's router would cut the stream).
      if (!sessionId && s?.sessionId && !window.location.pathname.startsWith("/s/")) {
        History.prototype.replaceState.call(window.history, window.history.state, "",
          `/s/${encodeURIComponent(s.sessionId)}`);
      }
    },
  });

  const resuming = agent.status === "resuming";
  const busy = agent.status === "busy";

  // Feed the graph panel: every graph from the most recent turn that produced one.
  const lastGraphKey = useRef("");
  useEffect(() => {
    for (let i = agent.messages.length - 1; i >= 0; i--) {
      const m = agent.messages[i];
      if (m.role !== "assistant") continue;
      const turnId = m.metadata?.turnId;
      const turn = agent.messages.filter((x) => x.role === "assistant" && (turnId ? x.metadata?.turnId === turnId : x === m));
      const parts = turn.flatMap(toolParts).filter((p) => graphOf(p));
      if (!parts.length) continue;
      const key = parts.map((p) => p.callId).join(",");
      if (key !== lastGraphKey.current) {
        lastGraphKey.current = key;
        onGraphUpdate(mergeGraphs(parts.map((p) => graphOf(p)!)));
      }
      return;
    }
  }, [agent.messages, onGraphUpdate]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [agent.messages.length]);

  const send = useCallback(
    (text: string) => {
      const message = text.trim();
      if (!message || resuming) return;
      setInput("");
      void agent.send(message);
    },
    [agent, resuming],
  );

  // Prompts that no tool call carries (e.g. the budget prompt). Tool approvals render on their call.
  const looseInteractions = useMemo(
    () => openInteractions(agent.view).filter((i) => !i.call && i.request.kind !== "sign-in" && i.answer === undefined),
    [agent.view],
  );

  const answer = useCallback(
    (interactionId: string, optionId: string) => void agent.respond([{ interactionId, optionId }]),
    [agent],
  );

  return (
    <Flex direction="column" h="100%">
      <Box flex={1} overflowY="auto" p={{ base: 3, md: 4 }} pb={{ base: "100px", md: 4 }}>
        <VStack gap={4} align="stretch">
          {agent.messages.length === 0 && !resuming && (
            <Box textAlign="center" py={{ base: 4, md: 8 }}>
              <Text fontSize={{ base: "md", md: "lg" }} fontWeight="medium" mb={2}>
                Welcome to the Context Graph Agent
              </Text>
              <Text color="gray.500" mb={4} fontSize="sm">
                Ask about customers, decisions, policies, or fraud patterns. Every answer is grounded in
                the decision graph and shown in the graph panel.
              </Text>
              <VStack gap={2} align="stretch" textAlign="left">
                {SUGGESTIONS.map((s) => (
                  <Text key={s} fontSize="sm" color="brand.600" cursor="pointer"
                    _hover={{ textDecoration: "underline" }} onClick={() => setInput(s)}>
                    → {s}
                  </Text>
                ))}
              </VStack>
            </Box>
          )}

          {resuming && agent.messages.length === 0 && (
            <Flex align="center" gap={2} p={3}><Spinner size="sm" /><Text fontSize="sm" color="gray.500">Loading conversation…</Text></Flex>
          )}

          {agent.messages.map((m) =>
            m.role === "user" ? (
              <UserBubble key={m.id} message={m} />
            ) : (
              <AssistantMessage
                key={m.id}
                message={m}
                disabled={resuming}
                onAnswer={answer}
                onDecisionSelect={onDecisionSelect}
              />
            ),
          )}

          {looseInteractions.map((i) => (
            <Box key={i.interactionId} p={3} borderWidth="1px" borderColor="orange.300" bg="orange.50" borderRadius="md">
              <Text fontSize="sm" mb={2}>{i.request.prompt}</Text>
              <HStack>
                {i.request.options?.map((o) => (
                  <Button key={o.id} size="xs" disabled={resuming} onClick={() => answer(i.interactionId, o.id)}>{o.label}</Button>
                ))}
              </HStack>
            </Box>
          ))}

          {busy && agent.messages.at(-1)?.role === "user" && (
            <Flex align="center" gap={2} p={3}><Spinner size="sm" color="brand.500" /><Text fontSize="sm" color="gray.500">Thinking…</Text></Flex>
          )}

          {agent.error && (
            <Box p={3} borderRadius="md" bg="red.50" borderWidth="1px" borderColor="red.200">
              <Text fontSize="sm" color="red.700">{friendlyError(agent.error)}</Text>
            </Box>
          )}
          <div ref={endRef} />
        </VStack>
      </Box>

      <Box p={{ base: 3, md: 4 }} borderTopWidth="1px" borderColor="border.default"
        position={{ base: "fixed", md: "relative" }} bottom={{ base: 0, md: "auto" }}
        left={{ base: 0, md: "auto" }} right={{ base: 0, md: "auto" }} bg="bg.surface" zIndex={10}>
        {selectedNode && (
          <Text fontSize="xs" color="gray.500" mb={1}>
            Context: selected {selectedNode.labels[0]}{" "}
            <b>{String(selectedNode.properties.name ?? selectedNode.properties.account_number ?? selectedNode.properties.decision_type ?? selectedNode.id)}</b>
            {" "}is sent with your next message.
          </Text>
        )}
        <Flex gap={2}>
          <Textarea value={input} onChange={(e) => setInput(e.target.value)} disabled={resuming}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input); } }}
            placeholder={busy ? "Add to the current request…" : "Ask about customers, decisions, or policies..."}
            rows={1} resize="none" flex={1} />
          {busy ? (
            <Button onClick={() => void agent.cancel()} variant="outline" colorPalette="red">Stop</Button>
          ) : (
            <IconButton aria-label="Send message" onClick={() => send(input)} colorPalette="brand" disabled={resuming}>
              <SendIcon />
            </IconButton>
          )}
        </Flex>
      </Box>
    </Flex>
  );
}

function friendlyError(error: unknown): string {
  const msg = error instanceof Error ? error.message : String(error);
  if (/budget|usage limit|sessionUsage/i.test(msg)) return "This conversation reached its demo budget. Start a new conversation to continue.";
  if (/401|403|bot/i.test(msg)) return "The request was blocked. Reload the page and try again.";
  if (/429/.test(msg)) return "Too many requests right now. Please wait a moment and try again.";
  return msg;
}

function UserBubble({ message }: { message: EveMessage }) {
  const text = message.parts.map((p) => (p.type === "text" ? p.text : "")).join("");
  return (
    <Flex justify="flex-end">
      <Box bg="brand.500" color="white" px={4} py={2} borderRadius="lg" maxW="85%" opacity={message.metadata?.status === "submitted" ? 0.7 : 1}>
        <Text fontSize="sm" whiteSpace="pre-wrap">{text}</Text>
        {message.metadata?.status === "failed" && <Text fontSize="xs">Not sent.</Text>}
      </Box>
    </Flex>
  );
}

function AssistantMessage({ message, disabled, onAnswer, onDecisionSelect }: {
  message: EveMessage;
  disabled: boolean;
  onAnswer: (interactionId: string, optionId: string) => void;
  onDecisionSelect: (d: Decision) => void;
}) {
  const tools = toolParts(message);
  // `tools` is a new array on every render (one per stream event), so key the merged graph on the
  // calls that carry one. A fresh graph object per event makes the graph view re-sync its state on
  // every event, and a long turn then trips React's nested-update limit inside eve's stream handler.
  const graphParts = tools.filter((t) => graphOf(t) !== null);
  const graphKey = graphParts.map((t) => t.callId).join(",");
  const graphPartsRef = useRef(graphParts);
  graphPartsRef.current = graphParts;
  const graph = useMemo(() => {
    const gs = graphPartsRef.current.map(graphOf).filter((g): g is GraphData => g !== null);
    return gs.length ? mergeGraphs(gs) : null;
  }, [graphKey]);
  const streaming = message.metadata?.status === "streaming";
  const approvals = tools.filter((t) => t.interaction?.status === "open" && t.interaction.request.kind === "approval");
  const recorded = tools.filter((t) => t.name === "record_decision" && t.state === "completed");
  const texts = message.parts.filter((p): p is Extract<EveMessagePart, { type: "text" }> => p.type === "text");

  return (
    <Box>
      <Box bg="bg.muted" px={4} py={3} borderRadius="lg" maxW="100%">
        {tools.length > 0 && <Activity tools={tools} />}
        {approvals.map((t) => (
          <ApprovalCard key={t.callId} part={t} disabled={disabled} onAnswer={onAnswer} />
        ))}
        {recorded.map((t) => (
          <RecordedDecisionCard key={t.callId} part={t} onSelect={onDecisionSelect} />
        ))}
        {texts.map((p, i) => (
          <Box key={p.id ?? i} fontSize="sm">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN}>{p.text}</ReactMarkdown>
          </Box>
        ))}
        {streaming && <Spinner size="xs" color="brand.500" mt={1} />}
      </Box>
      {graph && (
        <Box mt={2}>
          <InlineGraph graphData={graph} height="220px" onNodeClick={() => {}} />
          <Text fontSize="xs" color="gray.500" mt={1}>
            {graph.nodes.length} nodes, {graph.relationships.length} relationships
          </Text>
        </Box>
      )}
    </Box>
  );
}

const STATE_COLOR: Record<string, string> = {
  completed: "green", failed: "red", rejected: "orange", cancelled: "gray", approval: "orange",
  running: "blue", requested: "blue", streaming: "blue", blocked: "orange",
};

function Activity({ tools }: { tools: EveToolPart[] }) {
  const running = tools.some((t) => ["running", "requested", "streaming"].includes(t.state));
  return (
    <Box mb={3} pb={2} borderBottom="1px solid" borderColor="border.default">
      <Accordion.Root collapsible defaultValue={[]}>
        <Accordion.Item value="activity" border="none">
          <Accordion.ItemTrigger px={0} py={1} _hover={{ bg: "transparent" }}>
            <HStack flex="1" gap={2} flexWrap="wrap">
              <Badge colorPalette="purple" size="sm">Graph activity ({tools.length})</Badge>
              {running && <Spinner size="xs" />}
              <Text fontSize="xs" color="gray.500" lineClamp={1}>
                {tools.map((t) => t.label || t.name).join(" · ")}
              </Text>
            </HStack>
            <Accordion.ItemIndicator />
          </Accordion.ItemTrigger>
          <Accordion.ItemContent>
            <Accordion.ItemBody px={0} pb={1}>
              <VStack align="stretch" gap={2}>
                {tools.map((t) => (
                  <Box key={t.callId} p={2} bg="bg.surface" borderRadius="md" borderWidth="1px" borderColor="border.default">
                    <HStack mb={1}>
                      <Badge size="xs" colorPalette={STATE_COLOR[t.state] ?? "gray"}>{t.state}</Badge>
                      <Badge size="xs" variant="outline">{t.kind}</Badge>
                      <Text fontSize="xs" fontWeight="bold">{t.name}</Text>
                    </HStack>
                    {t.input !== undefined && <JsonBlock label="Input" value={t.input} max="140px" />}
                    {t.output !== undefined && <JsonBlock label="Result" value={(t.output as ToolOutput)?.result ?? t.output} max="220px" />}
                    {t.error && <Text fontSize="xs" color="red.600">{t.error.message}</Text>}
                  </Box>
                ))}
              </VStack>
            </Accordion.ItemBody>
          </Accordion.ItemContent>
        </Accordion.Item>
      </Accordion.Root>
    </Box>
  );
}

function JsonBlock({ label, value, max }: { label: string; value: unknown; max: string }) {
  return (
    <Box mb={1}>
      <Text fontSize="2xs" color="gray.500" fontWeight="semibold">{label}</Text>
      <Code display="block" whiteSpace="pre-wrap" p={2} borderRadius="md" fontSize="2xs" maxH={max} overflowY="auto">
        {safeJson(value)}
      </Code>
    </Box>
  );
}

function safeJson(v: unknown) {
  try { return JSON.stringify(v, null, 2); } catch { return String(v); }
}

type RecordInput = {
  decision_type?: string; category?: string; reasoning?: string; confidence_score?: number;
  risk_factors?: string[]; precedent_ids?: string[]; policy_ids?: string[]; requires_escalation?: boolean;
};

function ApprovalCard({ part, disabled, onAnswer }: {
  part: EveToolPart; disabled: boolean; onAnswer: (interactionId: string, optionId: string) => void;
}) {
  const i = part.interaction!;
  const input = (part.input ?? {}) as RecordInput;
  const submitted = i.answer !== undefined;
  return (
    <Box my={3} p={3} borderRadius="md" borderWidth="2px" borderColor="orange.300" bg={{ base: "orange.50", _dark: "orange.950" }}>
      <HStack mb={2}>
        <Badge colorPalette="orange">Approval required</Badge>
        <Text fontSize="sm" fontWeight="semibold">{i.request.prompt ?? part.label}</Text>
      </HStack>
      {part.name === "record_decision" && (
        <VStack align="stretch" gap={1} fontSize="xs" mb={3}>
          <HStack gap={2} flexWrap="wrap">
            {input.decision_type && <Badge colorPalette="purple">{input.decision_type}</Badge>}
            {input.category && <Badge>{input.category}</Badge>}
            {typeof input.confidence_score === "number" && <Badge colorPalette="blue">confidence {(input.confidence_score * 100).toFixed(0)}%</Badge>}
            {input.requires_escalation && <Badge colorPalette="red">escalation</Badge>}
          </HStack>
          {input.reasoning && <Text color="gray.700" _dark={{ color: "gray.300" }}>{input.reasoning}</Text>}
          {!!input.risk_factors?.length && <Text color="gray.500">Risk factors: {input.risk_factors.join(", ")}</Text>}
          <Text color="gray.500">
            Cites {input.precedent_ids?.length ?? 0} precedent(s) and {input.policy_ids?.length ?? 0} policy(ies). It is
            written to this conversation&apos;s copy of the graph only.
          </Text>
        </VStack>
      )}
      <HStack>
        {(i.request.options ?? []).map((o) => (
          <Button key={o.id} size="sm" disabled={disabled || submitted}
            colorPalette={/approve|allow|yes|accept/i.test(`${o.id} ${o.label}`) ? "green" : "gray"}
            variant={/approve|allow|yes|accept/i.test(`${o.id} ${o.label}`) ? "solid" : "outline"}
            onClick={() => onAnswer(i.interactionId, o.id)}>
            {o.label}
          </Button>
        ))}
        {submitted && <Spinner size="xs" />}
      </HStack>
    </Box>
  );
}

type RecordResult = {
  decision_id: string; status: string;
  linked?: { subjects: number; cited_precedents: number; policies: number; evidence_tool_calls: number };
  text_embedding?: boolean;
  structure?: { community_id?: number | null; similar?: number; approximate?: boolean } | null;
};

function RecordedDecisionCard({ part, onSelect }: { part: EveToolPart; onSelect: (d: Decision) => void }) {
  const r = (part.output as ToolOutput)?.result as RecordResult | undefined;
  const input = (part.input ?? {}) as RecordInput;
  if (!r) return null;
  return (
    <Box my={3} p={3} borderRadius="md" borderWidth="1px" borderColor="green.300" bg={{ base: "green.50", _dark: "green.950" }}>
      <HStack mb={1} gap={2} flexWrap="wrap">
        <Badge colorPalette="green">{r.status === "already_recorded" ? "Already recorded" : "Decision recorded"}</Badge>
        {input.decision_type && <Badge colorPalette="purple">{input.decision_type}</Badge>}
        {input.category && <Badge>{input.category}</Badge>}
        {r.structure?.approximate && <Badge variant="outline" title="Inductive FastRP: mean of its neighbours' embeddings">≈ approximate structure</Badge>}
      </HStack>
      {r.linked && (
        <Text fontSize="xs" color="gray.600" _dark={{ color: "gray.400" }}>
          Linked to {r.linked.subjects} subject(s), {r.linked.cited_precedents} precedent(s), {r.linked.policies} policy(ies)
          and {r.linked.evidence_tool_calls} evidence tool call(s)
          {typeof r.structure?.community_id === "number" ? ` · community ${r.structure.community_id}` : ""}
          {r.structure?.similar ? ` · ${r.structure.similar} similar decision(s)` : ""}.
        </Text>
      )}
      <Button size="xs" mt={2} variant="outline" onClick={() => onSelect({
        id: r.decision_id, decision_type: input.decision_type ?? "", category: input.category ?? "",
        reasoning: input.reasoning ?? "", risk_factors: input.risk_factors ?? [], status: "recorded",
        confidence_score: input.confidence_score,
      })}>
        Open decision trace
      </Button>
    </Box>
  );
}

const MARKDOWN: React.ComponentProps<typeof ReactMarkdown>["components"] = {
                  table: ({ children }) => (
                    <Box overflowX="auto" my={2}><Table.Root size="sm" variant="outline">{children}</Table.Root></Box>
                  ),
                  thead: ({ children }) => <Table.Header>{children}</Table.Header>,
                  tbody: ({ children }) => <Table.Body>{children}</Table.Body>,
                  tr: ({ children }) => <Table.Row>{children}</Table.Row>,
                  th: ({ children }) => <Table.ColumnHeader fontSize="xs">{children}</Table.ColumnHeader>,
                  td: ({ children }) => <Table.Cell fontSize="xs" verticalAlign="top">{children}</Table.Cell>,
                  p: ({ children }) => (
                    <Text mb={2} _last={{ mb: 0 }}>
                      {children}
                    </Text>
                  ),
                  strong: ({ children }) => (
                    <Text as="strong" fontWeight="bold">
                      {children}
                    </Text>
                  ),
                  em: ({ children }) => (
                    <Text as="em" fontStyle="italic">
                      {children}
                    </Text>
                  ),
                  ul: ({ children }) => (
                    <Box as="ul" pl={4} mb={2}>
                      {children}
                    </Box>
                  ),
                  ol: ({ children }) => (
                    <Box as="ol" pl={4} mb={2}>
                      {children}
                    </Box>
                  ),
                  li: ({ children }) => (
                    <Box as="li" mb={1}>
                      {children}
                    </Box>
                  ),
                  code: ({ children, className }) => {
                    const isInline = !className;
                    return isInline ? (
                      <Code fontSize="xs" px={1}>
                        {children}
                      </Code>
                    ) : (
                      <Box
                        as="pre"
                        bg="bg.emphasized"
                        p={3}
                        borderRadius="md"
                        overflow="auto"
                        mb={2}
                        fontSize="xs"
                      >
                        <code>{children}</code>
                      </Box>
                    );
                  },
                  h1: ({ children }) => (
                    <Text fontSize="lg" fontWeight="bold" mb={2} mt={3}>
                      {children}
                    </Text>
                  ),
                  h2: ({ children }) => (
                    <Text fontSize="md" fontWeight="bold" mb={2} mt={3}>
                      {children}
                    </Text>
                  ),
                  h3: ({ children }) => (
                    <Text fontSize="sm" fontWeight="bold" mb={1} mt={2}>
                      {children}
                    </Text>
                  ),
                  blockquote: ({ children }) => (
                    <Box
                      borderLeftWidth={3}
                      borderLeftColor="gray.300"
                      pl={3}
                      my={2}
                      color="gray.600"
                    >
                      {children}
                    </Box>
                  ),
                };

function SendIcon() {
  return (
    <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}
