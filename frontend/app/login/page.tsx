import type { Metadata } from "next";

export const metadata: Metadata = { title: "Sign in" };

const MESSAGES: Record<string, string> = {
  format: "That does not look like an API token.",
  rejected: "The API did not accept that token. It may be wrong, revoked, or its user disabled.",
  unreachable: "The API could not be reached. Is it running?",
};

export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const params = await searchParams;
  const error = typeof params.error === "string" ? MESSAGES[params.error] : undefined;
  return (
    <main className="login">
      <h1>TrojanTrace X</h1>
      <p className="lead">Sign in with the API token you were given.</p>
      {error ? (
        <p className="error" role="alert">
          {error}
        </p>
      ) : null}
      {params.expired ? <p className="notice">Your session ended. Sign in again.</p> : null}
      {params.signed_out ? <p className="notice">You are signed out.</p> : null}
      <form method="post" action="/session">
        <label htmlFor="token">API token</label>
        <input id="token" name="token" type="password" autoComplete="off" required />
        <button type="submit">Sign in</button>
      </form>
      <p className="label">
        The token is kept in a cookie that page scripts cannot read, and is only sent to the API by
        this server. Tokens are issued with <code>trojantrace-backend user add</code>.
      </p>
    </main>
  );
}
