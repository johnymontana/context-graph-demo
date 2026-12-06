"use client";

// The chat, driven by the eve agent through useEveAgent. Each answer shows the agent's work as a
// live timeline (tool steps with streamed progress, nested subagent cards, the analyst's thinking),
// a status strip says what it is doing and what it costs, each step can show the Cypher Relate ran,
// and names in answers are clickable entities that light up their node in the graph.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Badge, Box, Button, Code, Collapsible, Flex, HStack, IconButton, Input, Spinner, Table, Text, VStack,
} from "@chakra-ui/react";
import {
  LuBrain, LuCheck, LuChevronDown, LuChevronRight, LuCircleX, LuCode, LuHand, LuSend, LuSparkles, LuSquare, LuUsers,
} from "react-icons/lu";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useEveAgent, type EveMessage, type EveMessagePart, type EveToolPart } from "eve/react";
import { activity, callPreview, openInteractions, usage } from "eve/events";
import type { ConversationAgentSession } from "eve/client";
import type { Decision, GraphData, GraphNode } from "@/lib/api";
import type { QueryLogEntry } from "../../../agent/lib/inspect";
import type { InspectorTarget } from "./QueryInspector";
import { colorFor, displayName, humanize } from "./graph-style";

export interface ChatInterfaceProps {
  sessionId?: string;
  selectedNode?: GraphNode | null;
  onDecisionSelect: (decision: Decision) => void;
  onGraphUpdate: (data: GraphData) => void;
  onHighlight: (ids: string[]) => void;
  onEntityClick: (node: GraphNode) => void;
  onInspect: (target: InspectorTarget) => void;
}

const SUGGESTIONS: { title: string; prompt: string; tag: string }[] = [
  { tag: "Credit", title: "Credit limit decision", prompt: "Should we approve a credit limit increase for Jessica Norris? She's requesting a $25,000 limit increase." },
  { tag: "Subagents", title: "Parallel precedent review", prompt: "Do a thorough precedent review across credit, fraud and compliance for a $25,000 credit limit increase for Jessica Norris." },
  { tag: "Live graph", title: "Money cycles", prompt: "Is money cycling through any accounts? Show me the riskiest ring and who owns it." },
  { tag: "Live graph", title: "Path to a frozen account", prompt: "How is Jessica Norris connected to a frozen account?" },
  { tag: "Policy", title: "Wire transfer exception", prompt: "A customer wants to make a $15,000 wire transfer. What policies apply and are there similar past decisions?" },
  { tag: "Cypher", title: "Custom question", prompt: "Which employees made the most fraud decisions, and how many were escalated?" },
];

type ToolOutput = { result?: any; graph?: GraphData; queries?: QueryLogEntry[]; highlight?: string[]; progress?: Progress };
type Progress = { phase?: string; step?: number; of?: number; highlight?: string[]; detail?: string; researchers?: { category: string; status: string }[] };

const RUNNING = new Set(["running", "requested", "streaming", "pending"]);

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
  return { nodes: [...nodes.values()], relationships: [...rels.values()].filter((r) => nodes.has(r.startNodeId) && nodes.has(r.endNodeId)) };
}

const toolParts = (m: EveMessage) => m.parts.filter((p): p is EveToolPart => p.type === "tool" && !p.hidden && p.kind !== "control");

// Client-side estimate with the same default list prices as agent/lib/cost.ts.
const estimateUsd = (u: { inputTokens: number; cacheReadTokens: number; outputTokens: number; costUsd?: number }) =>
  typeof u.costUsd === "number" ? u.costUsd : (Math.max(0, u.inputTokens - u.cacheReadTokens) * 1.25 + u.cacheReadTokens * 0.125 + u.outputTokens * 10) / 1e6;
const compact = (n: number) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n));

export function ChatInterface({ sessionId, selectedNode, onDecisionSelect, onGraphUpdate, onHighlight, onEntityClick, onInspect }: ChatInterfaceProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const selectedRef = useRef<GraphNode | null | undefined>(selectedNode);
  selectedRef.current = selectedNode;

  const agent = useEveAgent({
    ...(sessionId ? { initialSession: { sessionId, streamIndex: 0 }, resume: true } : { prewarm: true }),
    followAgents: ({ depth }) => depth <= 2,
    prepareSend: (turn) => {
      const n = selectedRef.current;
      if (!n || turn.answers) return turn;
      const p = n.properties;
      return {
        ...turn,
        clientContext: {
          selected_graph_node: { element_id: n.id, labels: n.labels, id: String(p.id ?? ""), name: String(p.name ?? p.account_number ?? p.decision_type ?? "") },
        },
      };
    },
    onSessionChange: (s) => {
      // Give the conversation its own URL without remounting (Next's router would cut the stream).
      if (!sessionId && s?.sessionId && !window.location.pathname.startsWith("/s/")) {
        History.prototype.replaceState.call(window.history, window.history.state, "", `/s/${encodeURIComponent(s.sessionId)}`);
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

  // Light up what the current step touches: a running call's progress, else the last result's path.
  const lastHighlight = useRef("");
  useEffect(() => {
    const last = [...agent.messages].reverse().find((m) => m.role === "assistant");
    let ids: string[] = [];
    if (last) {
      const tools = toolParts(last);
      const running = tools.filter((t) => RUNNING.has(t.state));
      for (const t of running) {
        const p = (callPreview(agent.view, t.callId)?.output as ToolOutput | undefined)?.progress;
        if (p?.highlight?.length) ids = p.highlight;
      }
      if (!ids.length && !running.length) {
        const done = [...tools].reverse().find((t) => (t.output as ToolOutput | undefined)?.highlight?.length);
        ids = (done?.output as ToolOutput | undefined)?.highlight ?? [];
      }
    }
    const key = ids.join(",");
    if (key !== lastHighlight.current) {
      lastHighlight.current = key;
      onHighlight(ids);
    }
  }, [agent.messages, agent.view, onHighlight]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [agent.messages.length]);

  const send = useCallback((text: string) => {
    const message = text.trim();
    if (!message || resuming) return;
    setInput("");
    void agent.send(message);
  }, [agent, resuming]);

  const looseInteractions = useMemo(
    () => openInteractions(agent.view).filter((i) => !i.call && i.request.kind !== "sign-in" && i.answer === undefined),
    [agent.view],
  );
  const answer = useCallback((interactionId: string, optionId: string) => void agent.respond([{ interactionId, optionId }]), [agent]);

  // Entities for clickable names: every node any tool in this conversation returned.
  const entities = useMemo(() => buildEntityIndex(agent.messages), [agent.messages]);

  return (
    <Flex direction="column" h="100%">
      <Box flex={1} overflowY="auto" px={{ base: 3, md: 4 }} py={3}>
        <VStack gap={4} align="stretch">
          {agent.messages.length === 0 && !resuming && (
            <Box py={{ base: 2, md: 4 }}>
              <Text fontSize="lg" fontWeight="semibold" mb={1}>Ask the decision graph</Text>
              <Text color="fg.muted" mb={4} fontSize="sm">
                Every answer is grounded in the graph: watch each step run, see the Cypher behind it, and click names to find them in the graph.
              </Text>
              <VStack gap={2} align="stretch">
                {SUGGESTIONS.map((s) => (
                  <Box key={s.title} as="button" textAlign="left" p={3} borderRadius="lg" borderWidth="1px" borderColor="border.default"
                    bg="bg.surface" _hover={{ borderColor: "brand.400", bg: "bg.subtle" }} transition="all 0.15s"
                    onClick={() => { setInput(s.prompt); inputRef.current?.focus(); }}>
                    <HStack mb={0.5}><Text fontSize="sm" fontWeight="medium">{s.title}</Text><Badge size="xs" variant="subtle" colorPalette="brand">{s.tag}</Badge></HStack>
                    <Text fontSize="xs" color="fg.muted" lineClamp={2}>{s.prompt}</Text>
                  </Box>
                ))}
              </VStack>
            </Box>
          )}

          {resuming && agent.messages.length === 0 && (
            <Flex align="center" gap={2} p={3}><Spinner size="sm" /><Text fontSize="sm" color="fg.muted">Loading conversation…</Text></Flex>
          )}

          {agent.messages.map((m) =>
            m.role === "user" ? (
              <UserBubble key={m.id} message={m} />
            ) : (
              <AssistantMessage key={m.id} message={m} view={agent.view} agents={agent.agents} disabled={resuming} entities={entities}
                onAnswer={answer} onDecisionSelect={onDecisionSelect} onEntityClick={onEntityClick} onInspect={onInspect} />
            ),
          )}

          {looseInteractions.map((i) => (
            <Box key={i.interactionId} p={3} borderWidth="1px" borderColor="orange.300" bg={{ base: "orange.50", _dark: "orange.950" }} borderRadius="md">
              <Text fontSize="sm" mb={2}>{i.request.prompt}</Text>
              <HStack>{i.request.options?.map((o) => <Button key={o.id} size="xs" disabled={resuming} onClick={() => answer(i.interactionId, o.id)}>{o.label}</Button>)}</HStack>
            </Box>
          ))}

          {agent.error && (
            <Box p={3} borderRadius="md" bg={{ base: "red.50", _dark: "red.950" }} borderWidth="1px" borderColor="red.300">
              <Text fontSize="sm" color={{ base: "red.700", _dark: "red.200" }}>{friendlyError(agent.error)}</Text>
            </Box>
          )}
          <div ref={endRef} />
        </VStack>
      </Box>

      <StatusStrip view={agent.view} busy={busy} />

      <Box px={{ base: 3, md: 4 }} pb={3} pt={2} bg="bg.surface">
        {selectedNode && (
          <Text fontSize="xs" color="fg.muted" mb={1.5} lineClamp={1}>
            Context: <Box as="span" display="inline-block" w="8px" h="8px" borderRadius="full" bg={colorFor(selectedNode.labels[0] ?? "")} mr={1} />
            <b>{displayName(selectedNode)}</b> is sent with your next message
          </Text>
        )}
        <Flex gap={2} align="center" borderWidth="1px" borderColor="border.emphasized" borderRadius="xl" pl={3} pr={1} py={1}
          bg="bg.canvas" _focusWithin={{ borderColor: "brand.500", boxShadow: "0 0 0 1px var(--chakra-colors-brand-500)" }}>
          <Input ref={inputRef} value={input} onChange={(e) => setInput(e.target.value)} disabled={resuming} variant="flushed" border="none"
            _focusVisible={{ boxShadow: "none" }} size="sm" flex={1}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.nativeEvent.isComposing) { e.preventDefault(); send(input); } }}
            placeholder={busy ? "Add to the current request…" : "Ask about a customer, account, decision or policy…"} />
          {busy ? (
            <IconButton aria-label="Stop" size="sm" variant="ghost" colorPalette="red" onClick={() => void agent.cancel()}><LuSquare /></IconButton>
          ) : (
            <IconButton aria-label="Send message" size="sm" colorPalette="brand" borderRadius="lg" disabled={resuming || !input.trim()} onClick={() => send(input)}>
              <LuSend />
            </IconButton>
          )}
        </Flex>
      </Box>
    </Flex>
  );
}

function StatusStrip({ view, busy }: { view: ReturnType<typeof useEveAgent>["view"]; busy: boolean }) {
  const a = activity(view);
  const u = usage(view).total;
  const tokens = u.inputTokens + u.outputTokens;
  let label: string | null = null;
  if (a.kind === "thinking") label = "Thinking…";
  else if (a.kind === "calling") label = `Calling ${a.names.map((n) => n.replace(/^.*\./, "")).join(", ")}…`;
  else if (a.kind === "waiting-on-interaction") label = "Waiting for your approval";
  else if (a.kind === "waiting-on-tasks") label = "Waiting on background tasks…";
  else if (a.kind === "compacting") label = "Compacting the conversation…";
  else if (busy) label = "Working…";
  if (!label && !tokens) return null;
  return (
    <Flex px={{ base: 3, md: 4 }} py={1.5} gap={2} align="center" borderTopWidth="1px" borderColor="border.default" bg="bg.subtle" fontSize="xs" minH="30px">
      {label ? <><Spinner size="xs" color="brand.500" /><Text color="fg.muted" lineClamp={1} flex={1}>{label}</Text></> : <Text color="fg.subtle" flex={1}>Ready</Text>}
      {tokens > 0 && (
        <Text color="fg.muted" flexShrink={0} title={`${u.inputTokens.toLocaleString()} input (${u.cacheReadTokens.toLocaleString()} cached) · ${u.outputTokens.toLocaleString()} output tokens`}>
          {compact(tokens)} tokens · ~${estimateUsd(u).toFixed(3)}
        </Text>
      )}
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
      <Box bg="brand.600" color="white" px={4} py={2} borderRadius="2xl" borderBottomRightRadius="md" maxW="88%" opacity={message.metadata?.status === "submitted" ? 0.7 : 1}>
        <Text fontSize="sm" whiteSpace="pre-wrap">{text}</Text>
        {message.metadata?.status === "failed" && <Text fontSize="xs">Not sent.</Text>}
      </Box>
    </Flex>
  );
}

type Interactions = { onAnswer: (interactionId: string, optionId: string) => void; onDecisionSelect: (d: Decision) => void };

function AssistantMessage({ message, view, agents, disabled, entities, onAnswer, onDecisionSelect, onEntityClick, onInspect }: Interactions & {
  message: EveMessage;
  view: ReturnType<typeof useEveAgent>["view"];
  agents: Readonly<Record<string, ConversationAgentSession>>;
  disabled: boolean;
  entities: EntityIndex;
  onEntityClick: (n: GraphNode) => void;
  onInspect: (t: InspectorTarget) => void;
}) {
  const tools = toolParts(message);
  const streaming = message.metadata?.status === "streaming";
  const approvals = tools.filter((t) => t.interaction?.status === "open" && t.interaction.request.kind === "approval");
  const recorded = tools.filter((t) => t.name === "record_decision" && t.state === "completed");
  const texts = message.parts.filter((p): p is Extract<EveMessagePart, { type: "text" }> => p.type === "text");
  const reasoning = message.parts.filter((p): p is Extract<EveMessagePart, { type: "reasoning" }> => p.type === "reasoning" && !!p.text?.trim());
  const markdown = useMemo(() => markdownComponents(entities, onEntityClick), [entities, onEntityClick]);

  const inspect = useCallback((t: EveToolPart) => {
    const out = t.output as ToolOutput | undefined;
    const attempts = t.name === "execute_cypher"
      ? tools.filter((x) => x.name === "execute_cypher" && x.state === "completed").map((x) => ({
          input: (x.input ?? {}) as { query?: string },
          status: ((x.output as ToolOutput | undefined)?.result as any)?.status,
          queries: (x.output as ToolOutput | undefined)?.queries ?? [],
        }))
      : undefined;
    onInspect({ title: t.label || t.name, toolName: t.name, queries: out?.queries ?? [], attempts });
  }, [tools, onInspect]);

  return (
    <Box>
      {reasoning.length > 0 && <Thinking parts={reasoning} live={streaming && !texts.length} />}
      {tools.length > 0 && <Timeline tools={tools} view={view} agents={agents} onInspect={inspect} />}
      {approvals.map((t) => <ApprovalCard key={t.callId} part={t} disabled={disabled} onAnswer={onAnswer} />)}
      {recorded.map((t) => <RecordedDecisionCard key={t.callId} part={t} onSelect={onDecisionSelect} />)}
      {texts.map((p, i) => (
        <Box key={p.id ?? i} fontSize="sm" lineHeight="tall">
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdown}>{linkEntities(p.text, entities)}</ReactMarkdown>
        </Box>
      ))}
      {streaming && !tools.some((t) => RUNNING.has(t.state)) && <Spinner size="xs" color="brand.500" mt={1} />}
    </Box>
  );
}

function Thinking({ parts, live }: { parts: { text: string }[]; live: boolean }) {
  const text = parts.map((p) => p.text.trim()).join("\n\n");
  const lastLine = text.split("\n").filter(Boolean).at(-1) ?? "";
  return (
    <Collapsible.Root mb={2}>
      <Collapsible.Trigger asChild>
        <HStack as="button" gap={1.5} color="fg.muted" fontSize="xs" _hover={{ color: "fg" }} maxW="100%">
          <LuBrain />
          <Text fontWeight="medium" flexShrink={0}>Analyst&apos;s thinking</Text>
          {live && <Text lineClamp={1} fontStyle="italic" color="fg.subtle">{lastLine.replace(/\*\*/g, "")}</Text>}
          <LuChevronDown />
        </HStack>
      </Collapsible.Trigger>
      <Collapsible.Content>
        <Box mt={1} pl={3} borderLeftWidth="2px" borderColor="border.emphasized" fontSize="xs" color="fg.muted" whiteSpace="pre-wrap">
          {text.replace(/\*\*/g, "")}
        </Box>
      </Collapsible.Content>
    </Collapsible.Root>
  );
}

// --- Timeline --------------------------------------------------------------------------------

function StepIcon({ state, approval }: { state: string; approval?: boolean }) {
  if (approval) return <Box color="orange.500"><LuHand size={14} /></Box>;
  if (RUNNING.has(state)) return <Spinner size="xs" color="brand.500" />;
  if (state === "completed") return <Box color="green.500"><LuCheck size={14} /></Box>;
  if (state === "failed" || state === "rejected") return <Box color="red.500"><LuCircleX size={14} /></Box>;
  return <Box w="14px" h="14px" borderRadius="full" borderWidth="2px" borderColor="border.emphasized" />;
}

function Timeline({ tools, view, agents, onInspect }: {
  tools: EveToolPart[];
  view: ReturnType<typeof useEveAgent>["view"];
  agents: Readonly<Record<string, ConversationAgentSession>>;
  onInspect: (t: EveToolPart) => void;
}) {
  return (
    <VStack align="stretch" gap={0} mb={3} position="relative">
      <Box position="absolute" left="6px" top="10px" bottom="10px" w="2px" bg="border.default" />
      {tools.map((t) => (
        <Step key={t.callId} part={t} view={view} agents={agents} onInspect={onInspect} />
      ))}
    </VStack>
  );
}

function Step({ part, view, agents, onInspect }: {
  part: EveToolPart;
  view: ReturnType<typeof useEveAgent>["view"];
  agents: Readonly<Record<string, ConversationAgentSession>>;
  onInspect: (t: EveToolPart) => void;
}) {
  const [open, setOpen] = useState(false);
  const running = RUNNING.has(part.state);
  const preview = running ? callPreview(view, part.callId) : undefined;
  const progress = (preview?.output as ToolOutput | undefined)?.progress;
  const out = part.output as ToolOutput | undefined;
  const queries = out?.queries ?? (preview?.output as ToolOutput | undefined)?.queries ?? [];
  const engineMs = queries.reduce((s, q) => s + (q.engineMs ?? 0), 0);
  const approval = part.interaction?.status === "open";
  const children = Object.values(agents).filter((a) => "callId" in a.owner && a.owner.callId === part.callId);
  const label = (running && preview?.label) || part.label || part.name;

  return (
    <Box position="relative" pl={6} py={1}>
      <Box position="absolute" left={0} top="7px" bg="bg.surface" borderRadius="full"><StepIcon state={part.state} approval={approval} /></Box>
      <HStack gap={2} align="center" cursor="pointer" onClick={() => setOpen((o) => !o)}>
        <Text fontSize="sm" color={running ? "fg" : "fg.muted"} fontWeight={running ? "medium" : "normal"} lineClamp={1} flex={1}>{label}</Text>
        {queries.length > 0 && !running && (
          <Button size="2xs" variant="ghost" color="fg.muted" onClick={(e) => { e.stopPropagation(); onInspect(part); }} title="The Cypher this step ran, with Relate's plan">
            <LuCode /> {engineMs > 0 ? `${engineMs < 10 ? engineMs.toFixed(1) : Math.round(engineMs)} ms` : "query"}
          </Button>
        )}
        {open ? <LuChevronDown /> : <LuChevronRight />}
      </HStack>
      {running && progress?.phase && (
        <Box mt={0.5}>
          <Text fontSize="xs" color="brand.600" _dark={{ color: "brand.300" }}>{progress.phase}{progress.detail ? ` · ${progress.detail}` : ""}</Text>
          {progress.of ? (
            <Box mt={1} h="3px" bg="bg.emphasized" borderRadius="full" overflow="hidden" maxW="220px">
              <Box h="100%" bg="brand.500" w={`${Math.round(((progress.step ?? 0) / progress.of) * 100)}%`} transition="width 0.3s" />
            </Box>
          ) : null}
        </Box>
      )}
      {part.error && <Text fontSize="xs" color="red.500">{part.error.message}</Text>}
      {children.length > 0 && <SubagentCards children={children} progress={progress} />}
      {open && (
        <VStack align="stretch" gap={1} mt={1}>
          <Text fontSize="2xs" color="fg.subtle">{part.name} · {part.kind} · {part.state}</Text>
          {part.input !== undefined && <JsonBlock label="Input" value={part.input} max="140px" />}
          {out?.result !== undefined && <JsonBlock label="Result (what the model sees)" value={out.result} max="220px" />}
        </VStack>
      )}
    </Box>
  );
}

function SubagentCards({ children, progress }: { children: ConversationAgentSession[]; progress?: Progress }) {
  return (
    <Box mt={2} display="grid" gridTemplateColumns={{ base: "1fr", md: children.length > 1 ? "1fr 1fr" : "1fr" }} gap={2}>
      {children.map((c) => {
        const conv = c.observation.status === "not-followed" ? null : c.observation.conversation;
        const first = conv?.messages.find((m) => m.role === "user");
        const brief = first?.parts.map((p) => (p.type === "text" ? p.text : "")).join("") ?? "";
        const category = /Category:\s*(\w+)/.exec(brief)?.[1];
        const steps = conv?.messages.filter((m) => m.role === "assistant").flatMap(toolParts) ?? [];
        const working = steps.some((s) => RUNNING.has(s.state)) || conv?.messages.at(-1)?.metadata?.status === "streaming";
        const finished = progress?.researchers?.find((r) => r.category === category)?.status === "completed";
        return (
          <Box key={c.sessionId} p={2} borderRadius="md" borderWidth="1px" borderColor={working ? "brand.300" : "border.default"} bg="bg.subtle">
            <HStack gap={1.5} mb={1}>
              <LuUsers size={12} />
              <Text fontSize="xs" fontWeight="semibold">{humanize(c.name)}</Text>
              {category && <Badge size="xs" colorPalette="purple">{category}</Badge>}
              <Box ml="auto">{working ? <Spinner size="xs" /> : finished || steps.length ? <Box color="green.500"><LuCheck size={12} /></Box> : null}</Box>
            </HStack>
            {c.observation.status === "not-followed" && <Text fontSize="2xs" color="fg.subtle">Not followed</Text>}
            <VStack align="stretch" gap={0.5}>
              {steps.slice(-4).map((s) => (
                <HStack key={s.callId} gap={1.5}>
                  <StepIcon state={s.state} />
                  <Text fontSize="2xs" color="fg.muted" lineClamp={1}>{s.label || s.name}</Text>
                </HStack>
              ))}
              {steps.length > 4 && <Text fontSize="2xs" color="fg.subtle">+{steps.length - 4} earlier steps</Text>}
              {!steps.length && <Text fontSize="2xs" color="fg.subtle">Starting…</Text>}
            </VStack>
          </Box>
        );
      })}
    </Box>
  );
}

function JsonBlock({ label, value, max }: { label: string; value: unknown; max: string }) {
  return (
    <Box>
      <Text fontSize="2xs" color="fg.muted" fontWeight="semibold">{label}</Text>
      <Code display="block" whiteSpace="pre-wrap" p={2} borderRadius="md" fontSize="2xs" maxH={max} overflowY="auto">{safeJson(value)}</Code>
    </Box>
  );
}

function safeJson(v: unknown) {
  try { return JSON.stringify(v, null, 2); } catch { return String(v); }
}

// --- Entities in answers -----------------------------------------------------------------------

type EntityIndex = { names: { text: string; node: GraphNode; ci: boolean }[]; regex: RegExp | null; byKey: Map<string, GraphNode> };

const ENTITY_LABELS = new Set(["Person", "Organization", "Account", "Policy", "Employee", "Decision"]);
const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function buildEntityIndex(messages: readonly EveMessage[]): EntityIndex {
  const nodes = new Map<string, GraphNode>();
  for (const m of messages) for (const t of toolParts(m)) graphOf(t)?.nodes.forEach((n) => nodes.set(n.id, n));
  const byText = new Map<string, GraphNode[]>();
  for (const n of nodes.values()) {
    const label = n.labels[0] ?? "";
    if (!ENTITY_LABELS.has(label)) continue;
    const text = displayName(n);
    // Decision types are only unambiguous when one decision of that type is on screen.
    if (text.length < 4 || (label === "Decision" && !text.includes(" "))) continue;
    byText.set(text.toLowerCase(), [...(byText.get(text.toLowerCase()) ?? []), n]);
  }
  const names = [...byText.entries()]
    .filter(([, ns]) => ns.length === 1)
    .map(([, [node]]) => ({ text: displayName(node), node, ci: node.labels[0] === "Decision" }))
    .sort((a, b) => b.text.length - a.text.length)
    .slice(0, 200);
  const byKey = new Map(names.map((n) => [n.text.toLowerCase(), n.node]));
  const regex = names.length ? new RegExp(`(?<![\\w\\[/#-])(${names.map((n) => escapeRe(n.text)).join("|")})(?![\\w\\]])`, "gi") : null;
  return { names, regex, byKey };
}

/** Wraps entity names in markdown links to #entity:… (outside code spans and existing links). */
function linkEntities(text: string, idx: EntityIndex): string {
  if (!idx.regex) return text;
  return text
    .split(/(```[\s\S]*?```|`[^`]*`|\[[^\]]*\]\([^)]*\))/g)
    .map((seg, i) => {
      if (i % 2 === 1) return seg;
      return seg.replace(idx.regex!, (m) => {
        const node = idx.byKey.get(m.toLowerCase());
        if (!node) return m;
        const exact = node.labels[0] === "Decision" || displayName(node) === m;
        return exact ? `[${m}](#entity:${encodeURIComponent(m.toLowerCase())})` : m;
      });
    })
    .join("");
}

function markdownComponents(idx: EntityIndex, onEntityClick: (n: GraphNode) => void): React.ComponentProps<typeof ReactMarkdown>["components"] {
  return {
    a: ({ href, children }) => {
      if (href?.startsWith("#entity:")) {
        const node = idx.byKey.get(decodeURIComponent(href.slice(8)));
        if (node) {
          const color = colorFor(node.labels[0] ?? "");
          return (
            <Box as="button" display="inline" px={1} mx="1px" borderRadius="sm" fontWeight="medium" title={`${node.labels[0]}: show in graph`}
              style={{ background: `${color}22`, boxShadow: `inset 0 -2px 0 ${color}` }} _hover={{ opacity: 0.8 }}
              onClick={() => onEntityClick(node)}>
              {children}
            </Box>
          );
        }
      }
      return <a href={href} target="_blank" rel="noopener noreferrer" style={{ textDecoration: "underline" }}>{children}</a>;
    },
    table: ({ children }) => <Box overflowX="auto" my={2}><Table.Root size="sm" variant="outline">{children}</Table.Root></Box>,
    thead: ({ children }) => <Table.Header>{children}</Table.Header>,
    tbody: ({ children }) => <Table.Body>{children}</Table.Body>,
    tr: ({ children }) => <Table.Row>{children}</Table.Row>,
    th: ({ children }) => <Table.ColumnHeader fontSize="xs">{children}</Table.ColumnHeader>,
    td: ({ children }) => <Table.Cell fontSize="xs" verticalAlign="top">{children}</Table.Cell>,
    p: ({ children }) => <Text mb={2} _last={{ mb: 0 }}>{children}</Text>,
    strong: ({ children }) => <Text as="strong" fontWeight="semibold">{children}</Text>,
    em: ({ children }) => <Text as="em" fontStyle="italic">{children}</Text>,
    ul: ({ children }) => <Box as="ul" pl={5} mb={2} listStyleType="disc">{children}</Box>,
    ol: ({ children }) => <Box as="ol" pl={5} mb={2} listStyleType="decimal">{children}</Box>,
    li: ({ children }) => <Box as="li" mb={1}>{children}</Box>,
    code: ({ children, className }) =>
      !className ? <Code fontSize="xs" px={1}>{children}</Code> : <Box as="pre" bg="bg.emphasized" p={3} borderRadius="md" overflow="auto" mb={2} fontSize="xs"><code>{children}</code></Box>,
    h1: ({ children }) => <Text fontSize="lg" fontWeight="bold" mb={2} mt={3}>{children}</Text>,
    h2: ({ children }) => <Text fontSize="md" fontWeight="bold" mb={2} mt={3}>{children}</Text>,
    h3: ({ children }) => <Text fontSize="sm" fontWeight="bold" mb={1} mt={2}>{children}</Text>,
    blockquote: ({ children }) => <Box borderLeftWidth={3} borderLeftColor="border.emphasized" pl={3} my={2} color="fg.muted">{children}</Box>,
  };
}

// --- Approval and recorded decision ----------------------------------------------------------

type RecordInput = {
  decision_type?: string; category?: string; reasoning?: string; confidence_score?: number;
  risk_factors?: string[]; precedent_ids?: string[]; policy_ids?: string[]; requires_escalation?: boolean;
};

function ApprovalCard({ part, disabled, onAnswer }: { part: EveToolPart; disabled: boolean; onAnswer: (interactionId: string, optionId: string) => void }) {
  const i = part.interaction!;
  const input = (part.input ?? {}) as RecordInput;
  const submitted = i.answer !== undefined;
  return (
    <Box my={3} p={3} borderRadius="lg" borderWidth="2px" borderColor="orange.300" bg={{ base: "orange.50", _dark: "orange.950" }}>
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
          {input.reasoning && <Text>{input.reasoning}</Text>}
          {!!input.risk_factors?.length && <Text color="fg.muted">Risk factors: {input.risk_factors.join(", ")}</Text>}
          <Text color="fg.muted">
            Cites {input.precedent_ids?.length ?? 0} precedent(s) and {input.policy_ids?.length ?? 0} policy(ies). It is written to this
            conversation&apos;s copy of the graph only.
          </Text>
        </VStack>
      )}
      <HStack>
        {(i.request.options ?? []).map((o) => {
          const yes = /approve|allow|yes|accept/i.test(`${o.id} ${o.label}`);
          return (
            <Button key={o.id} size="sm" disabled={disabled || submitted} colorPalette={yes ? "green" : "gray"} variant={yes ? "solid" : "outline"}
              onClick={() => onAnswer(i.interactionId, o.id)}>{o.label}</Button>
          );
        })}
        {submitted && <Spinner size="xs" />}
      </HStack>
    </Box>
  );
}

type RecordResult = {
  decision_id: string; status: string;
  linked?: { subjects: number; cited_precedents: number; policies: number; evidence_tool_calls: number };
  structure?: { community_id?: number | null; similar?: number; approximate?: boolean } | null;
};

function RecordedDecisionCard({ part, onSelect }: { part: EveToolPart; onSelect: (d: Decision) => void }) {
  const r = (part.output as ToolOutput)?.result as RecordResult | undefined;
  const input = (part.input ?? {}) as RecordInput;
  if (!r) return null;
  return (
    <Box my={3} p={3} borderRadius="lg" borderWidth="1px" borderColor="green.300" bg={{ base: "green.50", _dark: "green.950" }}>
      <HStack mb={1} gap={2} flexWrap="wrap">
        <Badge colorPalette="green"><LuSparkles /> {r.status === "already_recorded" ? "Already recorded" : "Decision recorded"}</Badge>
        {input.decision_type && <Badge colorPalette="purple">{input.decision_type}</Badge>}
        {input.category && <Badge>{input.category}</Badge>}
        {r.structure?.approximate && <Badge variant="outline" title="Inductive FastRP: mean of its neighbours' embeddings">≈ approximate structure</Badge>}
      </HStack>
      {r.linked && (
        <Text fontSize="xs" color="fg.muted">
          Linked to {r.linked.subjects} subject(s), {r.linked.cited_precedents} precedent(s), {r.linked.policies} policy(ies) and{" "}
          {r.linked.evidence_tool_calls} evidence tool call(s)
          {typeof r.structure?.community_id === "number" ? ` · community ${r.structure.community_id}` : ""}
          {r.structure?.similar ? ` · ${r.structure.similar} similar decision(s)` : ""}.
        </Text>
      )}
      <Button size="xs" mt={2} variant="outline" onClick={() => onSelect({
        id: r.decision_id, decision_type: input.decision_type ?? "", category: input.category ?? "", reasoning: input.reasoning ?? "",
        risk_factors: input.risk_factors ?? [], status: "recorded", confidence_score: input.confidence_score,
      })}>
        Open decision trace
      </Button>
    </Box>
  );
}
