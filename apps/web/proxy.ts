import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";

// Under `vercel dev --local`, send browsers that hit the Next.js port directly to the Vercel router,
// so /eve/v1/* reaches the agent service.
export function proxy(request: NextRequest) {
  const routerHost = process.env.VERCEL_URL;
  const forwardedHost = request.headers.get("x-forwarded-host");
  if (process.env.__VERCEL_DEV_RUNNING === "1" && routerHost && forwardedHost !== routerHost) {
    const target = request.nextUrl.clone();
    target.protocol = "http:";
    target.host = routerHost;
    return NextResponse.redirect(target);
  }
  return NextResponse.next();
}
