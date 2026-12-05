import type { ChatRequest, ChatSSEEventDoc } from "./client";

export interface MemoryNoteItem {
  id: number;
  note: string;
  created_at: string;
}

export interface FocusPlanBlockPayload {
  start: string;
  end: string;
  category: string;
  label?: string;
}

export interface ProposalEventData {
  proposal_id: number;
  kind: "focus_plan" | "app_limit" | string;
  status: "pending" | "approved" | "rejected" | string;
  details: Record<string, unknown>;
  created_at: string;
  unit?: string;
  block_count?: number;
  planned_minutes_by_category?: Record<string, number>;
  planned_focus_minutes?: number;
  total_planned_minutes?: number;
}

export type ChatSSEEvent =
  | { event: "token"; data: { text: string } }
  | { event: "tool_call"; data: { id: string; name: string; args: Record<string, unknown> } }
  | { event: "tool_result"; data: { tool_call_id: string; name: string; summary: string } }
  | { event: "memory_used"; data: { notes: MemoryNoteItem[] } }
  | { event: "proposal"; data: ProposalEventData }
  | { event: "done"; data: { thread_id: string; answer: string } }
  | { event: "error"; data: { message: string; type?: string; thread_id?: string } };

// Compile-time check that ChatSSEEvent['event'] matches schema.d.ts ChatSSEEventDoc['event'].
type _VerifyEventsMatchOpenApi = ChatSSEEvent["event"] extends ChatSSEEventDoc["event"]
  ? ChatSSEEventDoc["event"] extends ChatSSEEvent["event"]
    ? true
    : never
  : never;
const _eventsChecked: _VerifyEventsMatchOpenApi = true;
void _eventsChecked;

function parseEventBlock(rawBlock: string): ChatSSEEvent | null {
  const lines = rawBlock.split("\n");
  let eventName = "";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    if (colon === -1) continue;
    const field = line.slice(0, colon);
    let value = line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") {
      eventName = value.trim();
    } else if (field === "data") {
      dataLines.push(value);
    }
  }

  if (!dataLines.length && !eventName) return null;
  const rawData = dataLines.join("\n");
  try {
    const parsed = rawData ? (JSON.parse(rawData) as unknown) : {};
    return {
      event: (eventName || "token") as ChatSSEEvent["event"],
      data: parsed,
    } as ChatSSEEvent;
  } catch (err) {
    return {
      event: "error",
      data: {
        message: `Malformed SSE JSON payload: ${err instanceof Error ? err.message : String(err)}`,
        type: "SSEParseError",
      },
    };
  }
}

export function createSseParser() {
  let buffer = "";

  function push(chunk: string): ChatSSEEvent[] {
    if (!chunk) return [];
    // Defer normalizing a trailing lone '\r' until the next chunk arrives in case '\r\n' straddles chunks.
    const combined = (buffer + chunk).replace(/\r\n/g, "\n");
    const hasTrailingCR = combined.endsWith("\r");
    const safe = (hasTrailingCR ? combined.slice(0, -1) : combined).replace(/\r/g, "\n");
    const parts = safe.split("\n\n");
    buffer = (parts.pop() ?? "") + (hasTrailingCR ? "\r" : "");

    const events: ChatSSEEvent[] = [];
    for (const block of parts) {
      if (!block.trim()) continue;
      const ev = parseEventBlock(block);
      if (ev) events.push(ev);
    }
    return events;
  }

  function flush(): ChatSSEEvent[] {
    const rest = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n").trim();
    buffer = "";
    if (!rest) return [];
    const ev = parseEventBlock(rest);
    return ev ? [ev] : [];
  }

  return {
    push,
    flush,
    getPending: () => buffer,
  };
}

export async function streamChat(
  request: ChatRequest,
  onEvent: (event: ChatSSEEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(request),
    signal,
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(text || `Chat request failed (${res.status})`);
  }
  if (!res.body) {
    throw new Error("Response body stream unavailable");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const parser = createSseParser();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const text = decoder.decode(value, { stream: true });
    for (const ev of parser.push(text)) {
      onEvent(ev);
    }
  }

  const tail = decoder.decode();
  if (tail) {
    for (const ev of parser.push(tail)) {
      onEvent(ev);
    }
  }
  for (const ev of parser.flush()) {
    onEvent(ev);
  }
}
