import { decisionTrace } from "@/lib/explorer";
export async function GET(req: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const depth = Math.min(Number(new URL(req.url).searchParams.get("depth") ?? 2) || 2, 3);
  return Response.json(await decisionTrace(id, depth));
}
