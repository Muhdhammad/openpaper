import { useCallback } from "react";
import { useAuth } from "@clerk/react";

const API_URL = import.meta.env.VITE_API_URL || "/api";
const CHAT_STREAM_TYPE = "application/x-ndjson";

async function readChatStream(response, onDelta) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new Error("The response stream ended early. Reload the chat or retry your question.");
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "complete") return event.result;
        if (event.type === "error") throw new Error(event.message);
        if (event.type === "delta" || event.type === "sources") onDelta(event);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/** Attach a fresh session token per request; never store tokens in localStorage. */
export default function useApi() {
  const { getToken } = useAuth();
  return useCallback(async (path, options = {}, onDelta) => {
    const token = await getToken();
    if (!token) throw new Error("Please sign in again.");
    const headers = new Headers(options.headers);
    headers.set("Authorization", `Bearer ${token}`);
    if (onDelta) headers.set("Accept", CHAT_STREAM_TYPE);
    const response = await fetch(`${API_URL}${path}`, {
      ...options,
      headers,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(typeof body?.detail === "string" ? body.detail : `Request failed (${response.status})`);
    }
    if (onDelta && response.headers.get("content-type")?.includes(CHAT_STREAM_TYPE)) {
      return readChatStream(response, onDelta);
    }
    if (headers.get("Accept") === "application/pdf") return response.blob();
    return response.json();
  }, [getToken]);
}
