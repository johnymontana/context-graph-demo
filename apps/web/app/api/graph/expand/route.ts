import { expandNode } from "@/lib/explorer";
export async function GET(req: Request) {
  const url = new URL(req.url);
  const id = url.searchParams.get("id");
  if (!id) return Response.json({ error: "id required" }, { status: 400 });
  const limit = Math.min(Number(url.searchParams.get("limit") ?? 40) || 40, 60);
  return Response.json(await expandNode(id, limit));
}
