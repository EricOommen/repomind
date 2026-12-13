import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

/** Renders an answer's Markdown (lists, code blocks, tables).
 *
 * Safe by construction: react-markdown ignores raw HTML in the input (we
 * deliberately don't add rehype-raw) and strips dangerous link protocols like
 * javascript:, so text from the model or from repository content can't
 * inject markup or scripts. */
export default function Markdown({ children }: { children: string }) {
  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ node, ...props }) => <a {...props} target="_blank" rel="noreferrer noopener" />,
        }}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}
