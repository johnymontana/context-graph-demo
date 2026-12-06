import type { Metadata } from "next";
import { Provider } from "@/components/ui/provider";
import { Analytics } from "@vercel/analytics/next";

const title = "Context Graph Agent";
const description =
  "Decision tracing over a context graph: Neo4j GDS analytics, an embedded Relate database and an eve agent";
const image = { url: "/og.png", width: 1200, height: 630, alt: "An agent's answer with its steps and the context graph it used" };

export const metadata: Metadata = {
  metadataBase: new URL("https://context-graph-demo.vercel.app"),
  title,
  description,
  openGraph: { type: "website", url: "/", siteName: title, title, description, images: [image] },
  twitter: { card: "summary_large_image", title, description, images: [image] },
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
