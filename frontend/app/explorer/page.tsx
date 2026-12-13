"use client";

import { useEffect, useState } from "react";
import { useCurrentRepo } from "@/hooks/useCurrentRepo";
import { listFiles, listSymbols, parseGithubUrl, type FileEntry, type SymbolEntry } from "@/services/api";

export default function ExplorerPage() {
  const { repoUrl, loaded } = useCurrentRepo();
  const [files, setFiles] = useState<FileEntry[]>([]);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const [symbols, setSymbols] = useState<SymbolEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  const parsed = repoUrl ? parseGithubUrl(repoUrl) : null;

  useEffect(() => {
    if (!parsed) return;
    listFiles(parsed.owner, parsed.name)
      .then((r) => setFiles(r.files))
      .catch((e) => setError(e.message));
  }, [repoUrl]);

  const selectFile = async (path: string) => {
    if (!parsed) return;
    setSelectedFile(path);
    const r = await listSymbols(parsed.owner, parsed.name, path);
    setSymbols(r.symbols);
  };

  if (!loaded) {
    return (
      <>
        <h1>Code Explorer</h1>
        <p className="status-text">Loading...</p>
      </>
    );
  }

  if (!repoUrl || !parsed) {
    return (
      <>
        <h1>Code Explorer</h1>
        <div className="card"><p className="status-text">No repository selected yet. Go to the Dashboard and index one first.</p></div>
      </>
    );
  }

  return (
    <>
      <h1>Code Explorer</h1>
      <h2 className="mono" style={{ fontSize: 13 }}>{repoUrl}</h2>
      {error && <p className="status-text error">{error}</p>}

      <div className="grid-two">
        <div className="card">
          <p className="status-text" style={{ marginBottom: 10 }}>Files ({files.length})</p>
          <table>
            <thead>
              <tr><th>Path</th><th>Fns</th><th>Classes</th></tr>
            </thead>
            <tbody>
              {files.map((f) => (
                <tr
                  key={f.path}
                  onClick={() => selectFile(f.path)}
                  style={{ cursor: "pointer", background: selectedFile === f.path ? "#0e141d" : undefined }}
                >
                  <td className="mono">{f.path}</td>
                  <td>{f.function_count}</td>
                  <td>{f.class_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <p className="status-text" style={{ marginBottom: 10 }}>
            {selectedFile ? `Symbols in ${selectedFile}` : "Select a file to see its symbols"}
          </p>
          {symbols.length > 0 && (
            <table>
              <thead>
                <tr><th>Type</th><th>Name</th><th>Lines</th></tr>
              </thead>
              <tbody>
                {symbols.map((s) => (
                  <tr key={s.id}>
                    <td><span className="badge">{s.chunk_type}</span></td>
                    <td className="mono">
                      {s.class_name && s.function_name ? `${s.class_name}.${s.function_name}` : s.function_name || s.class_name || "—"}
                    </td>
                    <td className="mono">{s.start_line}-{s.end_line}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </>
  );
}
