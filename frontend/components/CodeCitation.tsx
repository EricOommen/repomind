import type { Citation } from "@/services/api";

/** Renders a single citation as a chip linking to the exact file/line range
 * on GitHub.
 *
 * With the indexed commit, the link is a permalink to exactly the code that
 * was indexed, so the cited lines stay correct even after the repo changes.
 * Without it (repos indexed before commits were recorded), it falls back to
 * the latest code (HEAD), where line numbers can drift. */
export default function CodeCitation({
  citation,
  repoUrl,
  commit,
}: {
  citation: Citation;
  repoUrl: string;
  commit?: string | null;
}) {
  const ref = commit && /^[0-9a-f]{40}$/.test(commit) ? commit : "HEAD";
  const githubLink = `${repoUrl.replace(/\/$/, "")}/blob/${ref}/${citation.file_path}#L${citation.start_line}-L${citation.end_line}`;
  return (
    <a href={githubLink} target="_blank" rel="noreferrer" className="citation-chip">
      [{citation.index}] {citation.file_path}
      {citation.symbol ? ` — ${citation.symbol}` : ""} (L{citation.start_line}-{citation.end_line})
    </a>
  );
}
