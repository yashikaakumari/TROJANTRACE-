/** A SHA-256 shown short, with the full value one hover or copy away. */
export function Hash({ value }: { value: string | null | undefined }) {
  if (!value) return <span className="label">none</span>;
  return (
    <code className="mono" title={value}>
      {value.slice(0, 12)}…
    </code>
  );
}
