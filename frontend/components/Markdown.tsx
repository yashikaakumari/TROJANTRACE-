import type { ComponentProps } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function SafeLink({ href, children }: ComponentProps<"a">) {
  if (href && /^https:\/\//.test(href)) {
    return (
      <a href={href} rel="noopener noreferrer" target="_blank">
        {children}
      </a>
    );
  }
  // Links to repository files have no page in the dashboard.
  return <span>{children}</span>;
}

function Table(props: ComponentProps<"table">) {
  return (
    <div className="table-wrap">
      <table {...props} />
    </div>
  );
}

/** Published Markdown, rendered without raw HTML. */
export function Markdown({ text }: { text: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml components={{ a: SafeLink, table: Table }}>
        {text}
      </ReactMarkdown>
    </div>
  );
}
