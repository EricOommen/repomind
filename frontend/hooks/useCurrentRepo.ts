"use client";

import { useCallback, useEffect, useState } from "react";

const STORAGE_KEY = "repomind:current_repo_url";

/** Persists the currently-selected repo URL across screens via localStorage,
 * so navigating between the dashboard, chat, explorer and evaluation pages
 * doesn't lose context. Falls back gracefully if localStorage is unavailable
 * (e.g. private browsing) — state just doesn't persist across reloads. */
export function useCurrentRepo() {
  const [repoUrl, setRepoUrlState] = useState<string>("");
  // False until the saved repo has been read. Pages wait for this instead of
  // briefly rendering "No repository selected" on every load.
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    try {
      const stored = window.localStorage.getItem(STORAGE_KEY);
      if (stored) setRepoUrlState(stored);
    } catch {
      // ignore — localStorage unavailable
    }
    setLoaded(true);
  }, []);

  const setRepoUrl = useCallback((url: string) => {
    setRepoUrlState(url);
    try {
      window.localStorage.setItem(STORAGE_KEY, url);
    } catch {
      // ignore
    }
  }, []);

  return { repoUrl, setRepoUrl, loaded };
}
