"use client";

// Fallback for a rendering error below the root layout (the Chakra provider is still there).
import { useEffect } from "react";
import { Button, Flex, HStack, Text } from "@chakra-ui/react";

export default function Error({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <Flex h="100dvh" direction="column" align="center" justify="center" gap={3} p={6} bg="bg.canvas" textAlign="center">
      <Text fontSize="lg" fontWeight="semibold">Something went wrong</Text>
      <Text fontSize="sm" color="fg.muted" maxW="420px">
        The page hit an unexpected error. Reloading usually fixes it; a conversation with its own address picks up where it left off.
      </Text>
      <HStack>
        <Button size="sm" colorPalette="brand" onClick={() => window.location.reload()}>Reload the page</Button>
        <Button size="sm" variant="outline" onClick={() => retry()}>Try again</Button>
      </HStack>
    </Flex>
  );
}
