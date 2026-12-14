import { cookies } from "next/headers";
import type { NextRequest } from "next/server";

import { sameOrigin, seeOther } from "@/lib/origin";
import { SESSION_COOKIE, SESSION_SECONDS, apiBase } from "@/lib/session";

const TOKEN_PATTERN = /^[A-Za-z0-9_-]{16,200}$/;

/** Log in: check the token against the API, then keep it in an httpOnly cookie. */
export async function POST(request: NextRequest): Promise<Response> {
  if (!sameOrigin(request)) return new Response("cross-site request refused", { status: 403 });
  const form = await request.formData();
  const token = String(form.get("token") ?? "").trim();
  if (!TOKEN_PATTERN.test(token)) return seeOther("/login?error=format");
  let response: Response;
  try {
    response = await fetch(`${apiBase()}/me`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
  } catch {
    return seeOther("/login?error=unreachable");
  }
  if (!response.ok) return seeOther("/login?error=rejected");
  (await cookies()).set(SESSION_COOKIE, token, {
    httpOnly: true,
    sameSite: "strict",
    // TT_SECURE_COOKIE=1 when TLS ends at a proxy in front of this server.
    secure: process.env.TT_SECURE_COOKIE === "1" || request.nextUrl.protocol === "https:",
    path: "/",
    maxAge: SESSION_SECONDS,
  });
  return seeOther("/");
}
