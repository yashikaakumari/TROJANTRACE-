import type { Failure } from "@/lib/api";

const EXPLAIN: Record<number, string> = {
  403: "Your role does not allow this.",
  404: "Not found.",
  503: "The API could not be reached.",
};

/** Explain a failed API call without hiding its message. */
export function FailureNotice({ failure }: { failure: Failure }) {
  return (
    <p className="error" role="alert">
      <strong>{EXPLAIN[failure.status] ?? `The API returned ${failure.status}.`}</strong> {failure.detail}
    </p>
  );
}
