"use client";

// The graph panel (NVL). Shows what the agent's tools touched, lights up the nodes and paths the
// current step is working on, re-fits after each update, grows new nodes in, shows relationship
// labels only when zoomed in, and expands neighbours on double-click (answered in the browser by
// the Relate WASM worker).

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge, Box, CloseButton, Flex, HStack, IconButton, Spinner, Text, VStack } from "@chakra-ui/react";
import { LuFocus, LuLayers, LuPalette } from "react-icons/lu";
import type { GraphData, GraphNode, GraphRelationship } from "@/lib/api";
import { expandNode, getRelationshipsBetween } from "@/lib/api";
import {
  captionsFor, colorFor, COMMUNITY_PALETTE, HIGHLIGHT_COLOR, LABEL_DESCRIPTIONS, nodeSize, RECORDED_COLOR,
} from "./graph-style";

interface NvlNode { id: string; caption?: string; color?: string; size?: number; selected?: boolean; disabled?: boolean }
interface NvlRelationship { id: string; from: string; to: string; caption?: string; color?: string; width?: number; selected?: boolean; disabled?: boolean }

type Selected = { type: "node"; data: GraphNode } | { type: "relationship"; data: GraphRelationship };

export interface ContextGraphViewProps {
  graphData: GraphData | null;
  /** Node and relationship ids to emphasise (the current step, a path). Others fade. */
  highlightIds?: readonly string[];
  /** Select, centre and zoom to this node; bump focusSeq to repeat the same id. */
  focusNodeId?: string | null;
  focusSeq?: number;
  onNodeClick?: (nodeId: string, labels: string[], node?: GraphNode) => void;
  onGraphDataChange?: (graphData: GraphData) => void;
  onDecisionNodesChange?: (decisions: GraphNode[]) => void;
  onDecisionNodeClick?: (node: GraphNode) => void;
  height?: string;
  showLegend?: boolean;
  emptyHint?: string;
}

const ZOOM_FOR_LABELS = 1.15;

export function ContextGraphView({
  graphData, highlightIds, focusNodeId, focusSeq = 0, onNodeClick, onGraphDataChange, onDecisionNodesChange,
  onDecisionNodeClick, height = "100%", showLegend = true, emptyHint,
}: ContextGraphViewProps) {
  const [selected, setSelected] = useState<Selected | null>(null);
  const [isExpanding, setIsExpanding] = useState(false);
  const [colorMode, setColorMode] = useState<"label" | "community">("label");
  const [legendOpen, setLegendOpen] = useState(true);
  const [zoomedIn, setZoomedIn] = useState(false);
  const [data, setData] = useState<GraphData | null>(graphData);
  const [fresh, setFresh] = useState<{ ids: Set<string>; stage: number }>({ ids: new Set(), stage: 3 });
  const nvlRef = useRef<any>(null);
  const fitPending = useRef(true);

  const markFresh = useCallback((prev: GraphData | null, next: GraphData) => {
    const before = new Set(prev?.nodes.map((n) => n.id) ?? []);
    const ids = new Set(next.nodes.filter((n) => !before.has(n.id)).map((n) => n.id));
    setFresh({ ids, stage: ids.size && before.size ? 0 : 3 });
    fitPending.current = true;
  }, []);

  // Adopt a new graphData prop during render (not in an effect), so a streaming turn costs one commit.
  const [prevProp, setPrevProp] = useState(graphData);
  if (graphData !== prevProp) {
    setPrevProp(graphData);
    if (graphData) {
      markFresh(data, graphData);
      setData(graphData);
      setSelected(null);
    }
  }

  // Grow new nodes in over three frames.
  useEffect(() => {
    if (fresh.stage >= 3) return;
    const t = setTimeout(() => setFresh((f) => ({ ...f, stage: f.stage + 1 })), 140);
    return () => clearTimeout(t);
  }, [fresh]);

  useEffect(() => {
    if (data && onDecisionNodesChange) onDecisionNodesChange(data.nodes.filter((n) => n.labels.includes("Decision") && !n.properties.isSchemaNode));
  }, [data, onDecisionNodesChange]);

  // Focus requests (entity chips in chat, trace links).
  useEffect(() => {
    if (!focusNodeId || !data) return;
    const node = data.nodes.find((n) => n.id === focusNodeId);
    if (!node) return;
    setSelected({ type: "node", data: node });
    const t = setTimeout(() => nvlRef.current?.fit?.([focusNodeId], { maxZoom: 1.6 }), 60);
    return () => clearTimeout(t);
  }, [focusNodeId, focusSeq, data]);

  const highlight = useMemo(() => new Set(highlightIds ?? []), [highlightIds]);
  const highlighting = useMemo(() => !!data && data.nodes.some((n) => highlight.has(n.id)), [data, highlight]);

  const nvlData = useMemo(() => {
    if (!data) return { nodes: [] as NvlNode[], relationships: [] as NvlRelationship[] };
    const captions = captionsFor(data);
    const selectedNodeId = selected?.type === "node" ? selected.data.id : null;
    const selectedRelId = selected?.type === "relationship" ? selected.data.id : null;
    const nodes: NvlNode[] = data.nodes.map((node) => {
      const label = node.labels[0] ?? "Unknown";
      const p = node.properties;
      const community = typeof p.community_id === "number" ? p.community_id : null;
      const base = colorMode === "community" && community !== null ? COMMUNITY_PALETTE[community % COMMUNITY_PALETTE.length] : colorFor(label);
      const lit = highlight.has(node.id);
      const grow = fresh.ids.has(node.id) ? [0.35, 0.65, 0.9, 1][fresh.stage] : 1;
      const size = nodeSize(label, p) * grow * (lit ? 1.25 : 1) * (node.id === selectedNodeId ? 1.2 : 1);
      return {
        id: node.id,
        caption: captions.get(node.id),
        color: p.source === "agent" ? RECORDED_COLOR : base,
        size,
        selected: node.id === selectedNodeId || lit,
        disabled: highlighting && !lit && node.id !== selectedNodeId,
      };
    });
    const relationships: NvlRelationship[] = data.relationships.map((rel) => {
      const lit = highlight.has(rel.id) || (highlight.has(rel.startNodeId) && highlight.has(rel.endNodeId));
      return {
        id: rel.id,
        from: rel.startNodeId,
        to: rel.endNodeId,
        caption: zoomedIn || lit ? rel.type : undefined,
        color: lit ? HIGHLIGHT_COLOR : rel.type === "CAUSED" ? "#EF4444" : rel.type === "INFLUENCED" ? "#D97706" : undefined,
        width: lit ? 4 : undefined,
        selected: rel.id === selectedRelId,
        disabled: highlighting && !lit,
      };
    });
    return { nodes, relationships };
  }, [data, selected, colorMode, highlight, highlighting, fresh, zoomedIn]);

  const handleNodeClick = useCallback((n: NvlNode) => {
    const node = data?.nodes.find((x) => x.id === n.id);
    if (!node) return;
    setSelected({ type: "node", data: node });
    onNodeClick?.(node.id, node.labels, node);
    if (node.labels.includes("Decision")) onDecisionNodeClick?.(node);
  }, [data, onNodeClick, onDecisionNodeClick]);

  const handleNodeDoubleClick = useCallback(async (n: NvlNode) => {
    if (!data || isExpanding) return;
    setIsExpanding(true);
    try {
      const more = await expandNode(n.id);
      const have = new Set(data.nodes.map((x) => x.id));
      const nodes = [...data.nodes, ...more.nodes.filter((x) => !have.has(x.id))];
      const relIds = new Set(data.relationships.map((r) => r.id));
      let relationships = [...data.relationships, ...more.relationships.filter((r) => !relIds.has(r.id))];
      const between = await getRelationshipsBetween(nodes.map((x) => x.id));
      const all = new Set(relationships.map((r) => r.id));
      relationships = [...relationships, ...between.filter((r) => !all.has(r.id))];
      const next = { nodes, relationships };
      markFresh(data, next);
      setData(next);
      onGraphDataChange?.(next);
    } catch (e) {
      console.error("expand", e);
    } finally {
      setIsExpanding(false);
    }
  }, [data, isExpanding, markFresh, onGraphDataChange]);

  const handleRelClick = useCallback((r: NvlRelationship) => {
    const rel = data?.relationships.find((x) => x.id === r.id);
    if (rel) setSelected({ type: "relationship", data: rel });
  }, [data]);

  const fitAll = useCallback(() => {
    if (data?.nodes.length) nvlRef.current?.fit?.(data.nodes.map((n) => n.id), { maxZoom: 1.4 });
  }, [data]);

  const onLayoutDone = useCallback(() => {
    if (!fitPending.current) return;
    fitPending.current = false;
    const ids = highlighting ? data!.nodes.filter((n) => highlight.has(n.id)).map((n) => n.id) : data?.nodes.map((n) => n.id);
    if (ids?.length) nvlRef.current?.fit?.(ids, { maxZoom: 1.4 });
  }, [data, highlight, highlighting]);

  const onZoom = useCallback((zoom: number) => setZoomedIn(zoom >= ZOOM_FOR_LABELS), []);

  const labelsPresent = useMemo(() => {
    const counts = new Map<string, number>();
    data?.nodes.forEach((n) => counts.set(n.labels[0] ?? "?", (counts.get(n.labels[0] ?? "?") ?? 0) + 1));
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [data]);

  if (!data || data.nodes.length === 0) {
    return (
      <Flex h={height} align="center" justify="center" direction="column" gap={2} p={8}>
        <Text color="fg.muted" textAlign="center">No graph yet.</Text>
        <Text color="fg.subtle" fontSize="sm" textAlign="center">{emptyHint ?? "Ask the assistant about a customer, account or decision."}</Text>
      </Flex>
    );
  }

  return (
    <Box h={height} position="relative" bg="bg.canvas">
      {showLegend && (
        <Box position="absolute" top={3} left={3} zIndex={10} bg="bg.surface/90" backdropFilter="blur(6px)" borderRadius="lg"
          p={2} boxShadow="sm" borderWidth="1px" borderColor="border.default" maxW="230px">
          <HStack justify="space-between" mb={legendOpen ? 1 : 0}>
            <Text fontSize="xs" fontWeight="semibold" color="fg.muted">{data.nodes.length} nodes · {data.relationships.length} rels</Text>
            <HStack gap={0}>
              <IconButton aria-label="Colour by" title={`Colour by ${colorMode === "label" ? "Leiden community" : "label"}`} size="2xs" variant="ghost"
                onClick={() => setColorMode((m) => (m === "label" ? "community" : "label"))}><LuPalette /></IconButton>
              <IconButton aria-label="Fit graph" title="Fit to view" size="2xs" variant="ghost" onClick={fitAll}><LuFocus /></IconButton>
              <IconButton aria-label="Toggle legend" title="Legend" size="2xs" variant="ghost" onClick={() => setLegendOpen((o) => !o)}><LuLayers /></IconButton>
            </HStack>
          </HStack>
          {legendOpen && (
            <VStack align="stretch" gap={0.5}>
              {colorMode === "community" && <Text fontSize="2xs" color="fg.muted">Coloured by Leiden community</Text>}
              {labelsPresent.map(([label, n]) => (
                <HStack key={label} gap={2} title={LABEL_DESCRIPTIONS[label]}>
                  <Box w="10px" h="10px" borderRadius="full" bg={colorFor(label)} flexShrink={0} />
                  <Text fontSize="xs" flex={1} lineClamp={1}>{label}</Text>
                  <Text fontSize="2xs" color="fg.muted">{n}</Text>
                </HStack>
              ))}
              <Text fontSize="2xs" color="fg.muted" mt={1}>Size = PageRank · ★ recorded here · ≈ approximate · ❄ frozen · ⚑ flagged</Text>
              {!zoomedIn && <Text fontSize="2xs" color="fg.subtle">Zoom in for relationship labels</Text>}
            </VStack>
          )}
        </Box>
      )}

      {selected && <PropertiesPanel selected={selected} onClose={() => setSelected(null)} nodes={data.nodes} />}

      {isExpanding && (
        <Flex position="absolute" top={3} left="50%" transform="translateX(-50%)" zIndex={20} bg="bg.surface" borderRadius="full"
          px={3} py={1} boxShadow="md" borderWidth="1px" borderColor="border.default" align="center" gap={2}>
          <Spinner size="xs" /><Text fontSize="xs">Expanding in your browser…</Text>
        </Flex>
      )}

      <Text position="absolute" bottom={2} left={3} zIndex={5} fontSize="2xs" color="fg.subtle" pointerEvents="none">
        Scroll to zoom · drag to pan · click to inspect · double-click to expand
      </Text>

      <NvlGraph nvlRef={nvlRef} nodes={nvlData.nodes} relationships={nvlData.relationships} onNodeClick={handleNodeClick}
        onNodeDoubleClick={handleNodeDoubleClick} onRelationshipClick={handleRelClick} onCanvasClick={() => setSelected(null)}
        onLayoutDone={onLayoutDone} onZoom={onZoom} />
    </Box>
  );
}

function PropertiesPanel({ selected, onClose, nodes }: { selected: Selected; onClose: () => void; nodes: GraphNode[] }) {
  const props = Object.entries(selected.data.properties).filter(([k]) => !k.endsWith("_embedding") && k !== "isSchemaNode");
  const name = (id: string) => {
    const n = nodes.find((x) => x.id === id);
    return n ? String(n.properties.name ?? n.properties.account_number ?? n.properties.decision_type ?? n.labels[0]) : id;
  };
  return (
    <Box position="absolute" top={3} right={3} zIndex={10} bg="bg.surface" borderRadius="lg" p={3} w="300px" maxH="60%"
      overflow="auto" boxShadow="md" borderWidth="1px" borderColor="border.default">
      <Flex justify="space-between" align="center" mb={2}>
        <HStack gap={1} flexWrap="wrap">
          {selected.type === "node"
            ? selected.data.labels.map((l) => <Badge key={l} size="sm" style={{ backgroundColor: colorFor(l), color: "white" }}>{l}</Badge>)
            : <Badge size="sm">{selected.data.type}</Badge>}
        </HStack>
        <CloseButton size="xs" onClick={onClose} />
      </Flex>
      {selected.type === "relationship" && (
        <Text fontSize="xs" color="fg.muted" mb={2}>{name(selected.data.startNodeId)} → {name(selected.data.endNodeId)}</Text>
      )}
      <VStack align="stretch" gap={1}>
        {props.map(([k, v]) => (
          <Box key={k} fontSize="xs">
            <Text color="fg.muted" fontWeight="medium">{k}</Text>
            <Text wordBreak="break-word" whiteSpace="pre-wrap">{typeof v === "object" ? JSON.stringify(v) : String(v)}</Text>
          </Box>
        ))}
      </VStack>
    </Box>
  );
}

function NvlGraph({ nvlRef, nodes, relationships, onNodeClick, onNodeDoubleClick, onRelationshipClick, onCanvasClick, onLayoutDone, onZoom }: {
  nvlRef: React.RefObject<any>;
  nodes: NvlNode[];
  relationships: NvlRelationship[];
  onNodeClick: (node: NvlNode) => void;
  onNodeDoubleClick: (node: NvlNode) => void;
  onRelationshipClick: (rel: NvlRelationship) => void;
  onCanvasClick: () => void;
  onLayoutDone: () => void;
  onZoom: (zoom: number) => void;
}) {
  const [Nvl, setNvl] = useState<React.ComponentType<any> | null>(null);
  useEffect(() => {
    import("@neo4j-nvl/react").then((m) => setNvl(() => m.InteractiveNvlWrapper));
  }, []);
  // Callbacks NVL holds on to: route through refs so they always see current props.
  const cb = useRef({ onNodeClick, onNodeDoubleClick, onRelationshipClick, onCanvasClick, onLayoutDone, onZoom });
  cb.current = { onNodeClick, onNodeDoubleClick, onRelationshipClick, onCanvasClick, onLayoutDone, onZoom };
  const mouse = useMemo(() => ({
    onNodeClick: (n: NvlNode) => cb.current.onNodeClick(n),
    onNodeDoubleClick: (n: NvlNode) => cb.current.onNodeDoubleClick(n),
    onRelationshipClick: (r: NvlRelationship) => cb.current.onRelationshipClick(r),
    onCanvasClick: () => cb.current.onCanvasClick(),
    onZoom: (z: number) => cb.current.onZoom(z),
    onPan: true,
    onDrag: true,
  }), []);
  const nvlCallbacks = useMemo(() => ({
    onLayoutDone: () => cb.current.onLayoutDone(),
    onZoomTransitionDone: () => {
      const s = nvlRef.current?.getScale?.();
      if (typeof s === "number") cb.current.onZoom(s);
    },
  }), [nvlRef]);
  if (!Nvl) return <Flex h="100%" align="center" justify="center"><Spinner size="sm" /></Flex>;
  return (
    <Nvl ref={nvlRef} nodes={nodes} rels={relationships}
      nvlOptions={{ layout: "d3Force", renderer: "canvas", initialZoom: 1, minZoom: 0.08, maxZoom: 5, relationshipThickness: 1.5, disableTelemetry: true }}
      nvlCallbacks={nvlCallbacks} mouseEventCallbacks={mouse} style={{ width: "100%", height: "100%" }} />
  );
}
