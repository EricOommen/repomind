"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import CodeCitation from "@/components/CodeCitation";
import Markdown from "@/components/Markdown";
import { useCurrentRepo } from "@/hooks/useCurrentRepo";
import { WAKING_UP_HINT, useSlowHint } from "@/hooks/useSlowHint";
import Link from "next/link";
import { ApiError, askQuestion, getConversation, getMeta, type Citation } from "@/services/api";

interface Message {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  route?: string;
  commit?: string | null;
  searchQuery?: string; // set when a follow-up was rewritten before searching
  uncited?: boolean;
}

// Questions that make sense for any repository.
const EXAMPLE_QUESTIONS = [
  "Explain the overall architecture.",
  "What does this project do?",
  "Where is the main entry point?",
  "How are errors handled?",
];

// The conversation token is saved per repository, so a refresh (or coming
// back later) continues the same conversation. The token is the only way to
// open it: conversations aren't addressable by guessable ids.
const conversationKey = (repoUrl: string) => `repomind:conversation:${repoUrl}`;

function loadToken(repoUrl: string): string | null {
  try {
    return window.localStorage.getItem(conversationKey(repoUrl));
  } catch {
    return null;
  }
}

function saveToken(repoUrl: string, token: string | null) {
  try {
    if (token) window.localStorage.setItem(conversationKey(repoUrl), token);
    else window.localStorage.removeItem(conversationKey(repoUrl));
  } catch {
    // localStorage unavailable: the conversation just won't survive a refresh
  }
}

export default function ChatPage() {
  const { repoUrl, loaded } = useCurrentRepo();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [conversationId, setConversationId] = useState<string | undefined>(undefined);
  const [loading, setLoading] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [needsReindex, setNeedsReindex] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [retentionDays, setRetentionDays] = useState<number | null>(null);
  // A ref, not state: state updates aren't visible until the next render, so
  // two Enter presses in quick succession would both see loading === false.
  const inFlight = useRef(false);
  const slow = useSlowHint(loading);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    getMeta().then((m) => setRetentionDays(m.log_retention_days)).catch(() => setRetentionDays(null));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Restore the saved conversation for this repository, if any.
  useEffect(() => {
    if (!loaded || !repoUrl) return;
    const token = loadToken(repoUrl);
    setMessages([]);
    setConversationId(undefined);
    if (!token) return;
    setRestoring(true);
    getConversation(token, repoUrl)
      .then((conv) => {
        setConversationId(conv.conversation_id);
        setMessages(conv.messages.map((m) => ({
          role: m.role, content: m.content, citations: m.citations, commit: conv.indexed_commit,
        })));
      })
      .catch((e) => {
        if (e instanceof ApiError && e.status === 404) {
          saveToken(repoUrl, null); // expired or deleted: start fresh
          setNotice("Your previous conversation has expired, so this is a new one.");
        } else {
          setError(e.message);
        }
      })
      .finally(() => setRestoring(false));
  }, [loaded, repoUrl]);

  const newConversation = useCallback(() => {
    saveToken(repoUrl, null);
    setConversationId(undefined);
    setMessages([]);
    setError(null);
    setNotice(null);
  }, [repoUrl]);

  const send = async (raw: string) => {
    const question = raw.trim();
    if (!question || !repoUrl || inFlight.current) return;
    inFlight.current = true;
    setError(null);
    setNeedsReindex(false);
    setNotice(null);
    setMessages((m) => [...m, { role: "user", content: question }]);
    setInput("");
    setLoading(true);
    try {
      const result = await askQuestion(repoUrl, question, conversationId);
      setConversationId(result.conversation_id);
      saveToken(repoUrl, result.conversation_id);
      setMessages((m) => [...m, {
        role: "assistant", content: result.answer, citations: result.citations,
        route: result.route, commit: result.indexed_commit,
        searchQuery: result.search_query !== question ? result.search_query : undefined,
        uncited: result.uncited,
      }]);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404 && conversationId) {
        // The conversation expired between questions: start a new one.
        saveToken(repoUrl, null);
        setConversationId(undefined);
        setError("That conversation has expired. Ask again to start a new one.");
      } else {
        setError(e instanceof Error ? e.message : "Something went wrong");
        // 409: indexed with a different embedding model; it needs re-indexing.
        setNeedsReindex(e instanceof ApiError && e.status === 409);
      }
    } finally {
      setLoading(false);
      inFlight.current = false;
    }
  };

  if (!loaded) {
    return (
      <>
        <h1>Chat</h1>
        <p className="status-text">Loading...</p>
      </>
    );
  }

  if (!repoUrl) {
    return (
      <>
        <h1>Chat</h1>
        <div className="card">
          <p className="status-text">No repository selected yet. Go to the Dashboard and index one first.</p>
        </div>
      </>
    );
  }

  return (
    <>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "baseline" }}>
        <h1>Chat</h1>
        {messages.length > 0 && (
          <button onClick={newConversation} disabled={loading}
                  style={{ background: "transparent", border: "1px solid var(--panel-border)", fontSize: 12 }}>
            New conversation
          </button>
        )}
      </div>
      <h2 className="mono" style={{ fontSize: 13 }}>{repoUrl}</h2>

      {restoring && <p className="status-text">Restoring your conversation...</p>}
      {notice && <p className="status-text" style={{ marginBottom: 10 }}>{notice}</p>}

      {messages.length === 0 && !restoring && (
        <div className="card">
          <p className="status-text" style={{ marginBottom: 10 }}>Try asking:</p>
          <div className="row" style={{ flexWrap: "wrap", gap: 8 }}>
            {EXAMPLE_QUESTIONS.map((q) => (
              <button key={q} onClick={() => send(q)} disabled={loading}
                      style={{ background: "transparent", border: "1px solid var(--panel-border)", fontSize: 12 }}>
                {q}
              </button>
            ))}
          </div>
        </div>
      )}

      <div style={{ display: "flex", flexDirection: "column", gap: 14, marginBottom: 20 }}>
        {messages.map((m, i) => (
          <div key={i} className="card" style={{ marginBottom: 0, background: m.role === "user" ? "#0e141d" : undefined }}>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
              <strong style={{ fontSize: 12, color: "var(--text-dim)" }}>{m.role === "user" ? "You" : "RepoMind"}</strong>
              {m.route && <span className="badge">{m.route.replace(/_/g, " ")}</span>}
            </div>
            {m.searchQuery && (
              <p className="status-text" style={{ margin: "0 0 6px" }}>
                Searched for: <span className="mono">{m.searchQuery}</span>
              </p>
            )}
            {m.role === "assistant"
              ? <Markdown>{m.content}</Markdown>
              : <p style={{ whiteSpace: "pre-wrap", margin: 0 }}>{m.content}</p>}
            {m.uncited && (
              <p className="status-text error" style={{ marginTop: 8 }}>
                This answer doesn&apos;t cite any of the retrieved code, so it can&apos;t be checked against the
                repository. Treat it with caution.
              </p>
            )}
            {m.citations && m.citations.length > 0 && (
              <div className="citations-list">
                {m.citations.map((c) => (
                  <CodeCitation key={c.index} citation={c} repoUrl={repoUrl} commit={m.commit} />
                ))}
              </div>
            )}
          </div>
        ))}
        {loading && <p className="status-text">{slow ? WAKING_UP_HINT : "Thinking..."}</p>}
        {error && (
          <p className="status-text error">
            {error}
            {needsReindex && <> <Link href="/">Go to the dashboard</Link></>}
          </p>
        )}
        <div ref={bottomRef} />
      </div>

      <div className="row" style={{ position: "sticky", bottom: 16 }}>
        <input
          type="text"
          aria-label="Your question"
          placeholder="Ask a question about this repository..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !e.nativeEvent.isComposing && send(input)}
        />
        <button onClick={() => send(input)} disabled={loading || !input.trim()}>Send</button>
      </div>
      <p className="status-text" style={{ marginTop: 8, fontSize: 11 }}>
        {retentionDays && retentionDays > 0
          ? `Questions and answers are stored for up to ${retentionDays} days to debug and improve answers. Don't paste secrets.`
          : "Questions and answers are stored to debug and improve answers. Don't paste secrets."}
      </p>
    </>
  );
}
