"use client";

import { useEffect, useState } from "react";

/** True once `active` has been true for `afterMs` without finishing. Used to
 * explain long waits: a free-tier backend that was asleep takes 30-60 seconds
 * to answer its first request. */
export function useSlowHint(active: boolean, afterMs = 8000): boolean {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (!active) {
      setSlow(false);
      return;
    }
    const timer = setTimeout(() => setSlow(true), afterMs);
    return () => clearTimeout(timer);
  }, [active, afterMs]);
  return slow;
}

export const WAKING_UP_HINT =
  "Still working... If the server was asleep (free-tier hosting), the first request can take up to a minute.";
