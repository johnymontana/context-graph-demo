import { sampleGraph } from "@/lib/explorer";
export async function GET() {
  return Response.json(await sampleGraph(), { headers: { "Cache-Control": "public, s-maxage=86400" } });
}
