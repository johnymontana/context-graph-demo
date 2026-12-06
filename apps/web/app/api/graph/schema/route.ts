import { graphSchema } from "@/lib/explorer";
export async function GET() {
  return Response.json(await graphSchema(), { headers: { "Cache-Control": "public, s-maxage=86400" } });
}
