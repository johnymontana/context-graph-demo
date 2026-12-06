import { relationshipsBetween } from "@/lib/explorer";
export async function POST(req: Request) {
  const body = await req.json().catch(() => null);
  const ids = Array.isArray(body) ? body : body?.ids;
  if (!Array.isArray(ids) || !ids.every((x) => typeof x === "string")) {
    return Response.json({ error: "ids must be a string array" }, { status: 400 });
  }
  return Response.json({ relationships: await relationshipsBetween(ids) });
}
