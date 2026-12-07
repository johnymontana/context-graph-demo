"use client";

// Layout: the graph is the main panel, the chat docks on the left (resizable, collapsible), and a
// details panel slides in from the right only when needed: the decision trace, the query
// inspector, or the Cypher console. On small screens the three become tabs.

import { useCallback, useEffect, useRef, useState } from "react";
import { Badge, Box, Button, CloseButton, Flex, HStack, IconButton, Menu, Popover, Portal, Spinner, Tabs, Text } from "@chakra-ui/react";
import { LuDatabase, LuMenu, LuMessageSquare, LuMoon, LuNetwork, LuPanelLeftClose, LuPanelLeftOpen, LuPlus, LuSquareTerminal, LuSun, LuZap } from "react-icons/lu";
import { useTheme } from "next-themes";
import dynamic from "next/dynamic";
import { ChatInterface } from "@/components/ChatInterface";
import { DecisionTracePanel } from "@/components/DecisionTracePanel";
import { SchemaDrawer } from "@/components/SchemaDrawer";
import { QueryInspector, type InspectorTarget } from "@/components/QueryInspector";
import { CypherConsole, type ConsoleSeed } from "@/components/CypherConsole";
import { getSampleGraph, type Decision, type GraphData, type GraphNode } from "@/lib/api";
import { startGraphEngine, useGraphEngineStatus } from "@/lib/graph-engine";

function graphNodeToDecision(node: GraphNode): Decision {
  const p = node.properties;
  return {
    id: (p.id as string) || node.id,
    decision_type: (p.decision_type as string) || "unknown",
    category: (p.category as string) || "unknown",
    reasoning: (p.reasoning as string) || "",
    reasoning_summary: p.reasoning_summary as string | undefined,
    confidence_score: p.confidence_score as number | undefined,
    risk_factors: (p.risk_factors as string[]) || [],
    status: (p.status as string) || "unknown",
    decision_timestamp: p.decision_timestamp as string | undefined,
    timestamp: p.decision_timestamp as string | undefined,
  };
}

/** The visitor asked for reduced data use (Save-Data). */
const saveData = () => !!(navigator as Navigator & { connection?: { saveData?: boolean } }).connection?.saveData;

const ContextGraphView = dynamic(() => import("@/components/ContextGraphView").then((m) => m.ContextGraphView), { ssr: false });

type Panel = "trace" | "inspector" | "console";
type MobileTab = "chat" | "graph" | "details";

const LINKS = [
  { label: "Blog post", href: "https://lyonwj.com/blog/eve-relate-context-graph" },
  { label: "Original post", href: "https://neo4j.com/blog/genai/hands-on-with-context-graphs-and-neo4j/" },
  { label: "GitHub", href: "https://github.com/johnymontana/context-graph-demo" },
];

export function Workspace({ sessionId }: { sessionId?: string }) {
  const [selectedDecision, setSelectedDecision] = useState<Decision | null>(null);
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [graphDecisions, setGraphDecisions] = useState<Decision[]>([]);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [highlight, setHighlight] = useState<string[]>([]);
  const [focus, setFocus] = useState<{ id: string | null; seq: number }>({ id: null, seq: 0 });
  const [panel, setPanel] = useState<Panel | null>(null);
  const [inspector, setInspector] = useState<InspectorTarget | null>(null);
  const [consoleSeed, setConsoleSeed] = useState<ConsoleSeed | null>(null);
  const [chatOpen, setChatOpen] = useState(true);
  const [chatWidth, setChatWidth] = useState(440);
  const [mobileTab, setMobileTab] = useState<MobileTab>("chat");
  const [aboutOpen, setAboutOpen] = useState(false);

  // The in-browser graph engine downloads and loads the whole snapshot. Large screens show the graph
  // at once, so start it on mount; small screens wait until the Graph or Details tab is opened, and
  // with Save-Data on it starts only when something needs it (expand, trace, console, schema).
  const [engineWanted, setEngineWanted] = useState(false);
  useEffect(() => {
    if (saveData()) return;
    if (window.matchMedia("(min-width: 62em)").matches || mobileTab !== "chat") setEngineWanted(true);
  }, [mobileTab]);

  useEffect(() => {
    const w = Number(localStorage.getItem("cg-chat-width"));
    if (w >= 320 && w <= 760) setChatWidth(w);
    if (sessionId || localStorage.getItem("cg-about-seen")) return;
    const t = setTimeout(() => {
      localStorage.setItem("cg-about-seen", "1");
      setAboutOpen(true);
    }, 0);
    return () => clearTimeout(t);
  }, [sessionId]);

  // Start with the most influential decisions until the agent shows something (answered in the browser).
  useEffect(() => {
    if (!engineWanted) return;
    startGraphEngine();
    let cancelled = false;
    getSampleGraph().then((g) => { if (!cancelled) setGraphData((cur) => cur ?? g); }).catch((e) => console.error("sample graph", e));
    return () => { cancelled = true; };
  }, [engineWanted]);

  const openPanel = useCallback((p: Panel) => {
    setPanel(p);
    setMobileTab("details");
  }, []);

  const handleDecisionSelect = useCallback((d: Decision) => {
    setSelectedDecision(d);
    openPanel("trace");
  }, [openPanel]);

  // A new graph from the agent replaces what was selected: don't keep sending a node that's gone.
  const handleGraphUpdate = useCallback((g: GraphData) => {
    setGraphData(g);
    setSelectedNode(null);
  }, []);
  const handleHighlight = useCallback((ids: string[]) => setHighlight(ids), []);

  const handleNodeClick = useCallback((_id: string, _labels: string[], node?: GraphNode) => {
    setSelectedNode((cur) => (node && cur?.id !== node.id ? node : null));
  }, []);
  const clearSelection = useCallback(() => setSelectedNode(null), []);

  const handleDecisionNodesChange = useCallback((nodes: GraphNode[]) => setGraphDecisions(nodes.map(graphNodeToDecision)), []);
  const handleDecisionNodeClick = useCallback((node: GraphNode) => handleDecisionSelect(graphNodeToDecision(node)), [handleDecisionSelect]);

  const handleEntityClick = useCallback((node: GraphNode) => {
    setFocus((f) => ({ id: node.id, seq: f.seq + 1 }));
    setSelectedNode(node);
    setHighlight([node.id]);
    if (node.labels.includes("Decision")) handleDecisionSelect(graphNodeToDecision(node));
    else setMobileTab("graph");
  }, [handleDecisionSelect]);

  const handleInspect = useCallback((t: InspectorTarget) => {
    setInspector(t);
    openPanel("inspector");
  }, [openPanel]);

  const handleRunQuery = useCallback((statement: string, params: Record<string, unknown>) => {
    setConsoleSeed((s) => ({ statement, params, seq: (s?.seq ?? 0) + 1 }));
    openPanel("console");
  }, [openPanel]);

  const showConsoleGraph = useCallback((g: GraphData) => {
    setGraphData(g);
    setSelectedNode(null);
    setHighlight([]);
    setMobileTab("graph");
  }, []);

  return (
    <Flex direction="column" h="100dvh" bg="bg.canvas" overflow="hidden">
      <SchemaDrawer open={aboutOpen} onOpenChange={setAboutOpen} />
      <Header onAbout={() => setAboutOpen(true)} onConsole={() => (panel === "console" ? setPanel(null) : openPanel("console"))} />

      <Flex flex={1} minH={0} position="relative">
        {/* Chat, docked left */}
        <Flex direction="column" bg="bg.surface" borderRightWidth={{ lg: "1px" }} borderColor="border.default" minH={0}
          w={{ base: "100%", lg: `${chatWidth}px` }} flexShrink={0}
          display={{ base: mobileTab === "chat" ? "flex" : "none", lg: chatOpen ? "flex" : "none" }}>
          <HStack px={4} py={2} borderBottomWidth="1px" borderColor="border.default" justify="space-between" flexShrink={0}>
            <HStack gap={2}><LuMessageSquare /><Text fontWeight="semibold" fontSize="sm">Decision assistant</Text></HStack>
            <HStack gap={1}>
              <Button asChild size="2xs" variant="ghost"><a href="/"><LuPlus /> New</a></Button>
              <IconButton aria-label="Collapse chat" size="2xs" variant="ghost" display={{ base: "none", lg: "inline-flex" }} onClick={() => setChatOpen(false)}>
                <LuPanelLeftClose />
              </IconButton>
            </HStack>
          </HStack>
          <Box flex={1} minH={0}>
            <ChatInterface key={sessionId ?? "new"} sessionId={sessionId} selectedNode={selectedNode} onClearSelection={clearSelection}
              onDecisionSelect={handleDecisionSelect}
              onGraphUpdate={handleGraphUpdate} onHighlight={handleHighlight} onEntityClick={handleEntityClick} onInspect={handleInspect} />
          </Box>
        </Flex>
        {chatOpen && <ResizeHandle width={chatWidth} onChange={setChatWidth} />}

        {/* Graph, the main panel */}
        <Box flex={1} minW={0} position="relative" display={{ base: mobileTab === "graph" ? "block" : "none", lg: "block" }}>
          {!chatOpen && (
            <IconButton aria-label="Open chat" position="absolute" bottom={4} left={4} zIndex={20} size="sm" colorPalette="brand" borderRadius="full"
              boxShadow="lg" display={{ base: "none", lg: "inline-flex" }} onClick={() => setChatOpen(true)}>
              <LuPanelLeftOpen />
            </IconButton>
          )}
          <ContextGraphView graphData={graphData} highlightIds={highlight} focusNodeId={focus.id} focusSeq={focus.seq}
            onNodeClick={handleNodeClick} onSelectionClear={clearSelection} onDecisionNodesChange={handleDecisionNodesChange}
            onDecisionNodeClick={handleDecisionNodeClick} />
          {!panel && graphDecisions.length > 0 && (
            <Button position="absolute" top={3} right={3} zIndex={9} size="xs" variant="surface" display={{ base: "none", lg: "inline-flex" }}
              onClick={() => openPanel("trace")}>
              Decisions in view ({graphDecisions.length})
            </Button>
          )}
        </Box>

        {/* Details, slides in from the right */}
        <Flex direction="column" bg="bg.surface" borderLeftWidth={{ lg: "1px" }} borderColor="border.default" minH={0}
          w={{ base: "100%", lg: "440px", "2xl": "500px" }} flexShrink={0} boxShadow={{ lg: "-8px 0 24px -16px rgba(0,0,0,0.25)" }}
          display={{ base: mobileTab === "details" ? "flex" : "none", lg: panel ? "flex" : "none" }}
          css={{ animation: "cg-slide-in 0.18s ease-out", "@keyframes cg-slide-in": { from: { transform: "translateX(24px)", opacity: 0 }, to: { transform: "none", opacity: 1 } } }}>
          <Tabs.Root value={panel ?? "trace"} onValueChange={(e) => setPanel(e.value as Panel)} size="sm" variant="line" display="flex" flexDirection="column" h="100%">
            <HStack borderBottomWidth="1px" borderColor="border.default" pr={2} flexShrink={0}>
              <Tabs.List border="none" flex={1}>
                <Tabs.Trigger value="trace">Decision trace</Tabs.Trigger>
                <Tabs.Trigger value="inspector">Query inspector</Tabs.Trigger>
                <Tabs.Trigger value="console">Console</Tabs.Trigger>
              </Tabs.List>
              <CloseButton size="xs" display={{ base: "none", lg: "inline-flex" }} onClick={() => setPanel(null)} />
            </HStack>
            <Box flex={1} minH={0} overflowY="auto">
              <Tabs.Content value="trace" p={0}>
                <DecisionTracePanel decision={selectedDecision} onDecisionSelect={handleDecisionSelect} graphDecisions={graphDecisions} />
              </Tabs.Content>
              <Tabs.Content value="inspector" p={0}><QueryInspector target={inspector} onRun={handleRunQuery} /></Tabs.Content>
              <Tabs.Content value="console" p={0}><CypherConsole seed={consoleSeed} onShowGraph={showConsoleGraph} /></Tabs.Content>
            </Box>
          </Tabs.Root>
        </Flex>
      </Flex>

      {/* Mobile tabs */}
      <HStack display={{ base: "flex", lg: "none" }} borderTopWidth="1px" borderColor="border.default" bg="bg.surface" justify="space-around" py={1} flexShrink={0}>
        {([["chat", "Chat", LuMessageSquare], ["graph", "Graph", LuNetwork], ["details", "Details", LuDatabase]] as const).map(([v, label, Icon]) => (
          <Button key={v} size="sm" variant="ghost" flex={1} flexDirection="column" gap={0} h="auto" py={1}
            color={mobileTab === v ? "brand.500" : "fg.muted"} onClick={() => { setMobileTab(v); if (v === "details" && !panel) setPanel("trace"); }}>
            <Icon /><Text fontSize="2xs">{label}</Text>
          </Button>
        ))}
      </HStack>
    </Flex>
  );
}

const MIN_CHAT = 320;
const MAX_CHAT = 760;

function ResizeHandle({ width, onChange }: { width: number; onChange: (w: number) => void }) {
  const start = useRef<{ x: number; w: number } | null>(null);
  return (
    <Box display={{ base: "none", lg: "block" }} w="6px" ml="-3px" mr="-3px" zIndex={15} cursor="col-resize" position="relative"
      _hover={{ bg: "brand.400/40" }} _focusVisible={{ bg: "brand.400/60", outline: "none" }} transition="background 0.15s"
      title="Drag, or use the arrow keys, to resize"
      role="separator" aria-orientation="vertical" aria-label="Resize chat" tabIndex={0}
      aria-valuenow={width} aria-valuemin={MIN_CHAT} aria-valuemax={MAX_CHAT}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 80 : 24;
        const next = e.key === "ArrowLeft" ? width - step : e.key === "ArrowRight" ? width + step
          : e.key === "Home" ? MIN_CHAT : e.key === "End" ? MAX_CHAT : null;
        if (next === null) return;
        e.preventDefault();
        const w = Math.min(MAX_CHAT, Math.max(MIN_CHAT, next));
        onChange(w);
        localStorage.setItem("cg-chat-width", String(w));
      }}
      onPointerDown={(e) => {
        start.current = { x: e.clientX, w: width };
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!start.current) return;
        onChange(Math.min(MAX_CHAT, Math.max(MIN_CHAT, start.current.w + e.clientX - start.current.x)));
      }}
      onPointerUp={() => {
        start.current = null;
        localStorage.setItem("cg-chat-width", String(width));
      }} />
  );
}

function Header({ onAbout, onConsole }: { onAbout: () => void; onConsole: () => void }) {
  return (
    <Flex as="header" bg="bg.surface" borderBottomWidth="1px" borderColor="border.default" px={{ base: 3, md: 4 }} h="52px" align="center" gap={3} flexShrink={0}>
      <a href="https://neo4j.com" target="_blank" rel="noopener noreferrer" aria-label="Neo4j">
        <Box w="30px" h="30px" flexShrink={0}>
          <svg viewBox="0 0 100 100" width="100%" height="100%">
            <circle cx="50" cy="50" r="48" fill="#018BFF" />
            <g fill="white" stroke="white" strokeWidth="3">
              <circle cx="50" cy="30" r="8" /><circle cx="30" cy="65" r="8" /><circle cx="70" cy="65" r="8" />
              <line x1="50" y1="38" x2="33" y2="58" /><line x1="50" y1="38" x2="67" y2="58" /><line x1="38" y1="65" x2="62" y2="65" />
            </g>
          </svg>
        </Box>
      </a>
      <Box minW={0}>
        <Text fontWeight="bold" fontSize={{ base: "sm", md: "md" }} lineHeight="short" truncate>Context Graph Agent</Text>
        <Text fontSize="2xs" color="fg.muted" display={{ base: "none", md: "block" }}>Decision tracing · Neo4j GDS · Relate · eve</Text>
      </Box>
      <EngineBadge />
      <HStack gap={1} ml="auto" display={{ base: "none", md: "flex" }}>
        <Button size="xs" variant="ghost" onClick={onConsole}><LuSquareTerminal /> Cypher console</Button>
        {LINKS.map((l) => <Button key={l.label} asChild size="xs" variant="ghost"><a href={l.href} target="_blank" rel="noopener noreferrer">{l.label}</a></Button>)}
        <Button size="xs" variant="outline" onClick={onAbout}>About &amp; schema</Button>
        <ThemeToggle />
      </HStack>
      <Box ml="auto" display={{ base: "block", md: "none" }}>
        <Menu.Root>
          <Menu.Trigger asChild><IconButton aria-label="Menu" size="sm" variant="ghost"><LuMenu /></IconButton></Menu.Trigger>
          <Portal>
            <Menu.Positioner>
              <Menu.Content>
                <Menu.Item value="console" onClick={onConsole}>Cypher console</Menu.Item>
                {LINKS.map((l) => <Menu.Item key={l.label} value={l.label} asChild><a href={l.href} target="_blank" rel="noopener noreferrer">{l.label}</a></Menu.Item>)}
                <Menu.Item value="about" onClick={onAbout}>About &amp; schema</Menu.Item>
              </Menu.Content>
            </Menu.Positioner>
          </Portal>
        </Menu.Root>
      </Box>
    </Flex>
  );
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const dark = mounted && resolvedTheme === "dark";
  return (
    <IconButton aria-label="Toggle dark mode" size="xs" variant="ghost" onClick={() => setTheme(dark ? "light" : "dark")}>
      {dark ? <LuSun /> : <LuMoon />}
    </IconButton>
  );
}

/** A badge that explains itself on click (readable on touch screens, not only on hover). */
function Explained({ detail, children }: { detail: React.ReactNode; children: React.ReactElement }) {
  return (
    <Popover.Root positioning={{ placement: "bottom-start" }}>
      <Popover.Trigger asChild>{children}</Popover.Trigger>
      <Portal>
        <Popover.Positioner>
          <Popover.Content maxW="340px">
            <Popover.Arrow><Popover.ArrowTip /></Popover.Arrow>
            <Popover.Body fontSize="xs">{detail}</Popover.Body>
          </Popover.Content>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
}

function EngineBadge() {
  const s = useGraphEngineStatus();
  if (s.state === "idle") return null;
  if (s.state === "error") {
    return (
      <Explained detail={<>
        <Text mb={1}>The graph engine (Relate, WebAssembly) couldn&apos;t run in this browser, so expanding nodes, the decision trace and the Cypher console are unavailable. The chat still works.</Text>
        <Text color="fg.muted" fontFamily="mono" wordBreak="break-word">{s.error}</Text>
      </>}>
        <Badge as="button" colorPalette="red" variant="subtle" cursor="pointer" aria-label="Browser graph unavailable: show why">Browser graph unavailable</Badge>
      </Explained>
    );
  }
  if (s.state === "loading") {
    return (
      <HStack gap={1.5} px={2} py={0.5} borderRadius="full" bg="bg.subtle" display={{ base: "none", sm: "flex" }}>
        <Spinner size="xs" /><Text fontSize="2xs" color="fg.muted" truncate maxW="240px">{s.phase ?? "Loading the graph in your browser"}…</Text>
      </HStack>
    );
  }
  const secs = ((s.ms ?? 0) / 1000).toFixed(1);
  const detail = `Relate (WebAssembly) in a Web Worker: ${s.nodes?.toLocaleString()} nodes, ${s.relationships?.toLocaleString()} relationships` +
    `${s.vectors ? `, ${s.vectors} FastRP vectors` : ""}. ` +
    (s.source === "opfs" ? `Reopened from this browser's storage (OPFS) in ${secs} s.` : `Downloaded ${((s.bytes ?? 0) / 1e6).toFixed(1)} MB and loaded in ${secs} s${s.persisted ? "; cached in OPFS for next time" : ""}.`) +
    " Graph browsing, the decision trace and the console run here, not on the server.";
  return (
    <Explained detail={detail}>
      <HStack as="button" gap={1.5} px={2.5} py={1} borderRadius="full" borderWidth="1px" borderColor="green.400/50" bg="green.500/10" title={detail}
        cursor="pointer" display={{ base: "none", sm: "flex" }}>
        <Box color="green.500"><LuZap size={12} /></Box>
        <Text as="span" fontSize="2xs" fontWeight="medium" color={{ base: "green.700", _dark: "green.300" }} whiteSpace="nowrap">
          Graph running in your browser · {secs} s{s.source === "opfs" ? " · cached" : ""}
        </Text>
      </HStack>
    </Explained>
  );
}
