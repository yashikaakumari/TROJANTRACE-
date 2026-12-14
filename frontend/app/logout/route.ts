import { cookies } from "next/headers";
import type { NextRequest } from "next/server";

import { sameOrigin, seeOther } from "@/lib/origin";
import { SESSION_COOKIE } from "@/lib/session";

/** Log out: forget the token. The token itself stays valid until revoked with the backend CLI. */
export async function POST(request: NextRequest): Promise<Response> {
  if (!sameOrigin(request)) return new Response("cross-site request refused", { status: 403 });
  (await cookies()).delete(SESSION_COOKIE);
  return seeOther("/login?signed_out=1");
}
