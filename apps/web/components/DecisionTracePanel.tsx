"use client";

import { useState, useEffect } from "react";
import {
  Box,
  Text,
  Flex,
  Badge,
  VStack,
  HStack,
  Heading,
  Separator,
  Spinner,
  Button,
} from "@chakra-ui/react";
import {
  getDecision,
  getDecisionTrace,
  getStructuralLookalikes,
  type StructuralMatch,
  type Decision,
  type SimilarDecision,
  type CausalChain,
} from "@/lib/api";

/** Props that make a card act like a button for the keyboard and screen readers too. */
const clickable = (onClick: () => void, label: string) => ({
  role: "button",
  tabIndex: 0,
  "aria-label": label,
  cursor: "pointer",
  onClick,
  onKeyDown: (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onClick();
    }
  },
  _focusVisible: { outline: "2px solid", outlineColor: "brand.500", outlineOffset: "1px" },
});

const when = (d: Decision) => d.timestamp ?? d.decision_timestamp;

interface DecisionTracePanelProps {
  decision: Decision | null;
  onDecisionSelect: (decision: Decision) => void;
  graphDecisions?: Decision[]; // Decisions from the graph visualization
}

const DECISION_TYPE_COLORS: Record<string, string> = {
  approval: "green",
  rejection: "red",
  escalation: "purple",
  exception: "yellow",
  override: "orange",
  credit_approval: "green",
  credit_denial: "red",
  fraud_alert: "red",
  fraud_cleared: "green",
  trading_approval: "blue",
  trading_halt: "orange",
  exception_granted: "yellow",
  exception_denied: "red",
};

const CATEGORY_COLORS: Record<string, string> = {
  fraud: "red",
  credit: "blue",
  compliance: "purple",
  trading: "cyan",
  account_management: "green",
  support: "orange",
};

export function DecisionTracePanel({
  decision: selected,
  onDecisionSelect,
  graphDecisions = [],
}: DecisionTracePanelProps) {
  const [similarDecisions, setSimilarDecisions] = useState<SimilarDecision[]>(
    [],
  );
  const [causalChain, setCausalChain] = useState<CausalChain | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [full, setFull] = useState<Decision | null>(null);
  // True when the decision exists only in the agent's sandbox (recorded in this conversation).
  const [sandboxOnly, setSandboxOnly] = useState(false);
  const [lookalikes, setLookalikes] = useState<{ rows: StructuralMatch[]; ms?: number } | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLookalikes(null);
    setSimilarDecisions([]);
    setCausalChain(null);
    setFull(null);
    setSandboxOnly(false);
    setError(null);
    if (!selected) {
      setLoading(false);
      return;
    }

    const fetchData = async () => {
      setLoading(true);
      try {
        // Links in the trace carry only a summary: read the whole decision. A decision recorded in the
        // agent's sandbox isn't in the browser's snapshot, so the caller's copy stands.
        const [detail, trace] = await Promise.all([getDecision(selected.id), getDecisionTrace(selected.id, 2)]);
        if (cancelled) return;
        setFull(detail ? { ...selected, ...detail } : null);
        setSandboxOnly(!detail);
        setSimilarDecisions(trace.similar);
        setCausalChain(trace.causal);
        // Structural lookalikes by FastRP vector, searched live in the browser (exact top-k).
        getStructuralLookalikes(selected.id, 5)
          .then((r) => { if (!cancelled) setLookalikes({ rows: r.rows ?? [], ms: r.inspect?.engineMs }); })
          .catch(() => { if (!cancelled) setLookalikes(null); });
      } catch (e) {
        if (cancelled) return;
        console.error("Failed to fetch decision data:", e);
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void fetchData();
    return () => { cancelled = true; };
  }, [selected]);

  const decision = full ?? selected;

  // Only show decisions from the graph
  const decisionsToShow = graphDecisions;
  const listTitle = "Decisions in Graph";
  const listDescription =
    graphDecisions.length > 0
      ? "Decisions visible in the Context Graph. Click to view details, or double-click nodes in the graph to expand."
      : "Use the AI assistant to search for customers or decisions. Decision nodes will appear here when added to the graph.";

  // Show decisions list when no decision is selected
  if (!decision) {
    return (
      <Box p={4}>
        <VStack gap={4} align="stretch">
          <Heading size="sm">{listTitle}</Heading>
          <Text fontSize="sm" color="fg.muted">
            {listDescription}
          </Text>

          {graphDecisions.length > 0 && (
            <Badge colorPalette="blue" size="sm" alignSelf="flex-start">
              {graphDecisions.length} decision
              {graphDecisions.length !== 1 ? "s" : ""} in graph
            </Badge>
          )}

          {decisionsToShow.length > 0 ? (
            <VStack gap={2} align="stretch">
              {decisionsToShow.map((d) => (
                <RecentDecisionCard
                  key={d.id}
                  decision={d}
                  onClick={() => onDecisionSelect(d)}
                />
              ))}
            </VStack>
          ) : (
            <Text color="fg.muted" textAlign="center" py={4}>
              No decisions in graph yet.
            </Text>
          )}
        </VStack>
      </Box>
    );
  }

  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const categoryColor = CATEGORY_COLORS[decision.category] || "gray";

  return (
    <Box p={4}>
      <VStack gap={4} align="stretch">
        {/* Back button */}
        <Button
          size="sm"
          variant="outline"
          colorPalette="gray"
          onClick={() => onDecisionSelect(null as unknown as Decision)}
        >
          ← Back to list
        </Button>

        {/* Decision Header */}
        <Box>
          <HStack gap={2} mb={2} flexWrap="wrap">
            <Badge colorPalette={typeColor} size="lg">
              {decision.decision_type.replace(/_/g, " ")}
            </Badge>
            <Badge colorPalette={categoryColor} variant="outline">
              {decision.category}
            </Badge>
            {decision.status && (
              <Badge
                colorPalette={
                  decision.status === "approved"
                    ? "green"
                    : decision.status === "rejected"
                      ? "red"
                      : "yellow"
                }
              >
                {decision.status}
              </Badge>
            )}
          </HStack>
          <Text fontSize="sm" color="fg.muted">
            {when(decision)
              ? new Date(when(decision)!).toLocaleString()
              : loading ? "…" : sandboxOnly ? "Recorded in this conversation" : "Unknown date"}
          </Text>
          <Text fontSize="xs" color="fg.subtle" mt={1}>
            ID: {decision.id.slice(0, 8)}...
          </Text>
        </Box>

        {error && (
          <Box p={3} borderRadius="md" bg={{ base: "red.50", _dark: "red.950" }} borderWidth="1px" borderColor="red.300">
            <Text fontSize="sm" color={{ base: "red.700", _dark: "red.200" }}>
              Couldn&apos;t load this decision&apos;s trace: {error}
            </Text>
          </Box>
        )}

        <Separator />

        {/* Reasoning */}
        <Box>
          <Heading size="sm" mb={2}>
            Reasoning
          </Heading>
          <Box
            bg="bg.subtle"
            p={3}
            borderRadius="md"
            fontSize="sm"
            whiteSpace="pre-wrap"
          >
            {decision.reasoning || (loading ? <Spinner size="xs" /> : "No reasoning provided.")}
          </Box>
        </Box>

        {/* Confidence, maker, policies */}
        <HStack gap={6} align="start" flexWrap="wrap">
          <Box>
            <Text fontSize="xs" color="fg.muted" mb={1}>
              Confidence Score
            </Text>
            <Text fontWeight="medium">
              {typeof decision.confidence_score === "number"
                ? `${(decision.confidence_score * 100).toFixed(0)}%`
                : "N/A"}
            </Text>
          </Box>
          {decision.made_by && (
            <Box>
              <Text fontSize="xs" color="fg.muted" mb={1}>
                Made by
              </Text>
              <Text fontWeight="medium">{decision.made_by}</Text>
            </Box>
          )}
          {!!decision.policies?.length && (
            <Box minW={0} flex={1}>
              <Text fontSize="xs" color="fg.muted" mb={1}>
                Policies applied
              </Text>
              <Text fontSize="sm">{decision.policies.join(", ")}</Text>
            </Box>
          )}
        </HStack>

        {/* Risk Factors */}
        {Array.isArray(decision.risk_factors) &&
          decision.risk_factors.length > 0 && (
            <Box>
              <Heading size="sm" mb={2}>
                Risk Factors
              </Heading>
              <Flex gap={2} flexWrap="wrap">
                {decision.risk_factors.map((factor, idx) => (
                  <Badge key={idx} colorPalette="orange" variant="subtle">
                    {String(factor).replace(/_/g, " ")}
                  </Badge>
                ))}
              </Flex>
            </Box>
          )}

        <Separator />

        {/* Causal Chain */}
        <Box>
          <Heading size="sm" mb={2}>
            Causal Chain
          </Heading>
          {loading ? (
            <Flex justify="center" py={4}>
              <Spinner size="sm" />
            </Flex>
          ) : causalChain ? (
            <VStack gap={2} align="stretch">
              {/* Causes */}
              {causalChain.causes && causalChain.causes.length > 0 && (
                <Box>
                  <Text fontSize="xs" color="fg.muted" mb={1}>
                    Caused by ({causalChain.causes.length})
                  </Text>
                  {causalChain.causes.map((cause) => (
                    <DecisionCard
                      key={cause.id}
                      decision={cause}
                      onClick={() => onDecisionSelect(cause)}
                      direction="cause"
                    />
                  ))}
                </Box>
              )}

              {/* Effects */}
              {causalChain.effects && causalChain.effects.length > 0 && (
                <Box>
                  <Text fontSize="xs" color="fg.muted" mb={1}>
                    Led to ({causalChain.effects.length})
                  </Text>
                  {causalChain.effects.map((effect) => (
                    <DecisionCard
                      key={effect.id}
                      decision={effect}
                      onClick={() => onDecisionSelect(effect)}
                      direction="effect"
                    />
                  ))}
                </Box>
              )}

              {(!causalChain.causes || causalChain.causes.length === 0) &&
                (!causalChain.effects || causalChain.effects.length === 0) && (
                  <Text fontSize="sm" color="fg.muted">
                    No causal relationships found.
                  </Text>
                )}
            </VStack>
          ) : (
            <Text fontSize="sm" color="fg.muted">
              No causal chain data.
            </Text>
          )}
        </Box>

        <Separator />

        {/* Similar Decisions */}
        <Box>
          <Heading size="sm" mb={2}>
            Similar Decisions
          </Heading>
          {loading ? (
            <Flex justify="center" py={4}>
              <Spinner size="sm" />
            </Flex>
          ) : similarDecisions.length > 0 ? (
            <VStack gap={2} align="stretch">
              {similarDecisions.map((similar) => (
                <SimilarDecisionCard
                  key={similar.decision.id}
                  similarDecision={similar}
                  onClick={() => onDecisionSelect(similar.decision)}
                />
              ))}
            </VStack>
          ) : (
            <Text fontSize="sm" color="fg.muted">
              No similar decisions found.
            </Text>
          )}
        </Box>

        {lookalikes && lookalikes.rows.length > 0 && (
          <>
            <Separator />
            <Box>
              <HStack mb={1} gap={2}>
                <Heading size="sm">Structural lookalikes</Heading>
                <Badge size="xs" colorPalette="green" variant="subtle">
                  computed in your browser{lookalikes.ms != null ? ` · ${lookalikes.ms.toFixed(1)} ms` : ""}
                </Badge>
              </HStack>
              <Text fontSize="xs" color="fg.muted" mb={2}>
                Nearest decisions by 128-dimension FastRP graph embedding: an exact vector search run by Relate (WebAssembly) in this tab.
              </Text>
              <VStack gap={1.5} align="stretch">
                {lookalikes.rows.map((m) => (
                  <HStack key={m.id} p={2} borderRadius="md" bg="bg.subtle" _hover={{ bg: "bg.emphasized" }} gap={2}
                    {...clickable(() => onDecisionSelect({ id: m.id, decision_type: m.decision_type, category: m.category, reasoning: m.summary ?? "", risk_factors: [], status: "" }),
                      `Open ${m.decision_type.replace(/_/g, " ")} decision`)}>
                    <Badge size="xs" colorPalette={CATEGORY_COLORS[m.category] || "gray"}>{m.category}</Badge>
                    <Text fontSize="xs" flex={1} lineClamp={1}>{m.decision_type.replace(/_/g, " ")}{m.summary ? ` · ${m.summary}` : ""}</Text>
                    <Text fontSize="2xs" color="fg.muted" fontFamily="mono">{m.score.toFixed(3)}</Text>
                  </HStack>
                ))}
              </VStack>
            </Box>
          </>
        )}
      </VStack>
    </Box>
  );
}

// Recent decision card for the list view
function RecentDecisionCard({
  decision,
  onClick,
}: {
  decision: Decision;
  onClick: () => void;
}) {
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const categoryColor = CATEGORY_COLORS[decision.category] || "gray";

  return (
    <Box
      bg="bg.subtle"
      p={3}
      borderRadius="md"
      _hover={{ bg: "bg.emphasized" }}
      {...clickable(onClick, `Open ${decision.decision_type.replace(/_/g, " ")} decision`)}
      borderLeftWidth="3px"
      borderLeftColor={`${typeColor}.500`}
    >
      <HStack justify="space-between" mb={1} flexWrap="wrap" gap={1}>
        <HStack gap={1}>
          <Badge size="sm" colorPalette={typeColor}>
            {decision.decision_type}
          </Badge>
          <Badge size="sm" colorPalette={categoryColor} variant="outline">
            {decision.category}
          </Badge>
        </HStack>
        {typeof decision.confidence_score === "number" && (
          <Text fontSize="xs" color="fg.muted">
            {(decision.confidence_score * 100).toFixed(0)}% conf
          </Text>
        )}
      </HStack>
      <Text fontSize="sm" color="fg.muted" lineClamp={2}>
        {decision.reasoning?.slice(0, 120) || "No reasoning"}
        {decision.reasoning && decision.reasoning.length > 120 ? "..." : ""}
      </Text>
      <HStack justify="space-between" mt={2}>
        <Text fontSize="xs" color="fg.subtle">
          {when(decision)
            ? new Date(when(decision)!).toLocaleDateString()
            : ""}
        </Text>
        {Array.isArray(decision.risk_factors) &&
          decision.risk_factors.length > 0 && (
            <Badge size="sm" colorPalette="orange" variant="subtle">
              {decision.risk_factors.length} risk factors
            </Badge>
          )}
      </HStack>
    </Box>
  );
}

// Decision card for causal chain
function DecisionCard({
  decision,
  onClick,
  direction,
}: {
  decision: Decision;
  onClick: () => void;
  direction: "cause" | "effect";
}) {
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const arrow = direction === "cause" ? "^" : "v";

  return (
    <Box
      bg="bg.subtle"
      p={2}
      borderRadius="md"
      _hover={{ bg: "bg.emphasized" }}
      {...clickable(onClick, `Open ${direction === "cause" ? "cause" : "effect"}: ${decision.decision_type.replace(/_/g, " ")}`)}
      mb={1}
    >
      <HStack gap={2}>
        <Text color={direction === "cause" ? "blue.500" : "green.500"}>
          {arrow}
        </Text>
        <Badge size="sm" colorPalette={typeColor}>
          {decision.decision_type.replace(/_/g, " ")}
        </Badge>
        <Text fontSize="xs" color="fg.muted" flex={1} truncate>
          {decision.category}
        </Text>
      </HStack>
    </Box>
  );
}

// Similar decision card with similarity score
function SimilarDecisionCard({
  similarDecision,
  onClick,
}: {
  similarDecision: SimilarDecision;
  onClick: () => void;
}) {
  const { decision, similarity_score, similarity_type } = similarDecision;
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";

  return (
    <Box
      bg="bg.subtle"
      p={3}
      borderRadius="md"
      _hover={{ bg: "bg.emphasized" }}
      {...clickable(onClick, `Open similar decision: ${decision.decision_type.replace(/_/g, " ")}`)}
    >
      <HStack justify="space-between" mb={1}>
        <Badge size="sm" colorPalette={typeColor}>
          {decision.decision_type.replace(/_/g, " ")}
        </Badge>
        <HStack gap={1}>
          <Badge size="sm" variant="outline">
            {similarity_type}
          </Badge>
          <Text fontSize="xs" fontWeight="bold" color="brand.500">
            {(similarity_score * 100).toFixed(0)}%
          </Text>
        </HStack>
      </HStack>
      <Text fontSize="sm" color="fg.muted" lineClamp={2}>
        {decision.reasoning?.slice(0, 150) || "No reasoning"}...
      </Text>
      <Text fontSize="xs" color="fg.subtle" mt={1}>
        {(decision.timestamp ?? decision.decision_timestamp)
          ? new Date(
              decision.timestamp ?? decision.decision_timestamp ?? "",
            ).toLocaleDateString()
          : ""}
      </Text>
    </Box>
  );
}
