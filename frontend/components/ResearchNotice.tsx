/** The label every research result carries. */
export function ResearchNotice() {
  return (
    <p className="notice">
      <strong>Research grade.</strong> These are results from controlled experiments on small models with
      backdoors we planted ourselves. They are evidence about the methods, not a guarantee about any
      model.
    </p>
  );
}
