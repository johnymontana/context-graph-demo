import type { Metadata } from "next";
import { Provider } from "@/components/ui/provider";
import { Analytics } from "@vercel/analytics/next";

export const metadata: Metadata = {
  title: "Context Graph Agent",
  description: "Decision tracing over a context graph: Neo4j GDS analytics, an embedded Relate database and an eve agent",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>
        <Provider>{children}</Provider>
        <Analytics />
      </body>
    </html>
  );
}
