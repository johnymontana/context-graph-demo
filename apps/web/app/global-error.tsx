"use client";

// Fallback for an error in the root layout itself: it replaces the layout, so no Chakra theme here.
export default function GlobalError({ error }: { error: unknown; retry: () => void }) {
  console.error(error);
  return (
    <html lang="en">
      <body style={{ margin: 0, fontFamily: "system-ui, sans-serif", colorScheme: "light dark" }}>
        <title>Context Graph Agent</title>
        <main style={{ minHeight: "100dvh", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 12, padding: 24, textAlign: "center" }}>
          <h1 style={{ fontSize: 20, margin: 0 }}>Something went wrong</h1>
          <p style={{ margin: 0, maxWidth: 420, opacity: 0.75 }}>The page hit an unexpected error. Reloading usually fixes it.</p>
          <button onClick={() => window.location.reload()}
            style={{ padding: "8px 16px", borderRadius: 6, border: "none", background: "#0073e6", color: "white", fontSize: 14, cursor: "pointer" }}>
            Reload the page
          </button>
        </main>
      </body>
    </html>
  );
}
