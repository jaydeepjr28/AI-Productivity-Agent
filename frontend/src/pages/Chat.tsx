import { useEffect, useMemo, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertCircle,
  BookmarkCheck,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  Square,
  Wrench,
  X,
} from "lucide-react";
import {
  ApiError,
  useProposalDecision,
  useProposals,
  useThreadMessages,
  type ProposalPublic,
  type ThreadMessagePublic,
} from "@/api/client";
import {
  streamChat,
  type FocusPlanBlockPayload,
  type MemoryNoteItem,
  type ProposalEventData,
} from "@/api/sse";
import { Badge, Button, Card, CardContent, CardHeader, CardTitle } from "@/components/ui";

const THREAD_STORAGE_KEY = "ai_tracer_chat_thread_id";
const MESSAGES_STORAGE_PREFIX = "ai_tracer_chat_messages_";

const SUGGESTED_PROMPTS = [
  "How did my week go?",
  "Which app took the most time overall?",
  "Plan my day",
  "Create a weekend limit capping chrome.exe at 35 minutes per day",
];

interface ToolTraceItem {
  id: string;
  name: string;
  args: Record<string, unknown>;
  summary?: string;
  status: "running" | "done";
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  stopped?: boolean;
  error?: { friendly: string; raw?: string };
  retryPrompt?: string;
  tools: ToolTraceItem[];
  memoryUsed: MemoryNoteItem[];
  proposals: ProposalEventData[];
  trailOpen: boolean;
}

function createThreadId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `thread-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function loadInitialThreadId(): string {
  try {
    const saved = localStorage.getItem(THREAD_STORAGE_KEY);
    if (saved) return saved;
    const next = createThreadId();
    localStorage.setItem(THREAD_STORAGE_KEY, next);
    return next;
  } catch {
    return createThreadId();
  }
}

function loadSavedMessages(threadId: string): ChatMessage[] {
  try {
    const raw = localStorage.getItem(`${MESSAGES_STORAGE_PREFIX}${threadId}`);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as ChatMessage[];
    if (!Array.isArray(parsed)) return [];
    // Clear stale in-flight flags after a page reload.
    return parsed.map((m) => ({
      ...m,
      streaming: false,
      tools: (m.tools ?? []).map((t) => ({ ...t, status: t.summary ? "done" : t.status })),
    }));
  } catch {
    return [];
  }
}

function saveThreadMessages(threadId: string, messages: ChatMessage[]): void {
  try {
    localStorage.setItem(`${MESSAGES_STORAGE_PREFIX}${threadId}`, JSON.stringify(messages));
  } catch {
    // Ignore storage quota errors cleanly.
  }
}

function formatErrorBanner(rawMessage: string): { friendly: string; raw?: string } {
  const low = rawMessage.toLowerCase();
  if (
    low.includes("429") ||
    low.includes("resource_exhausted") ||
    low.includes("resourceexhausted") ||
    low.includes("rate limit") ||
    low.includes("quota")
  ) {
    return {
      friendly: "Model is busy, try again in a few seconds.",
      raw: rawMessage,
    };
  }
  return { friendly: rawMessage || "Something went wrong while streaming the response." };
}

function mapHistoryMessages(rows: ThreadMessagePublic[]): ChatMessage[] {
  return rows.map((row) => ({
    id: row.id,
    role: row.role,
    content: row.content,
    streaming: false,
    tools: (row.tools ?? []).map((t) => ({
      id: t.id,
      name: t.name,
      args: (t.args ?? {}) as Record<string, unknown>,
      summary: t.summary || undefined,
      status: "done",
    })),
    memoryUsed: (row.memory_used ?? []).map((n) => ({
      id: Number(n.id ?? 0),
      note: String(n.note ?? ""),
      created_at: String(n.created_at ?? ""),
    })),
    proposals: (row.proposals ?? []) as unknown as ProposalEventData[],
    trailOpen: false,
  }));
}

function formatDaysLabel(days: unknown): string {
  if (typeof days === "string") {
    const low = days.toLowerCase();
    if (low === "all" || low === "") return "Every day";
    if (low === "weekdays") return "Weekdays";
    if (low === "weekends") return "Weekends";
    return days;
  }
  if (Array.isArray(days) && days.length > 0) {
    return days
      .map((d) => String(d).trim().slice(0, 3))
      .map((s) => s.charAt(0).toUpperCase() + s.slice(1).toLowerCase())
      .join(", ");
  }
  return "Every day";
}

function statusBadgeVariant(status: string): "warning" | "success" | "destructive" | "secondary" {
  if (status === "approved") return "success";
  if (status === "rejected") return "destructive";
  if (status === "pending") return "warning";
  return "secondary";
}

function AssistantMarkdown({ content }: { content: string }) {
  return (
    <div className="text-sm leading-relaxed text-foreground space-y-2 break-words">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          p: ({ children }) => <p className="leading-relaxed last:mb-0">{children}</p>,
          ul: ({ children }) => <ul className="list-disc pl-5 space-y-1">{children}</ul>,
          ol: ({ children }) => <ol className="list-decimal pl-5 space-y-1">{children}</ol>,
          li: ({ children }) => <li className="leading-relaxed">{children}</li>,
          h1: ({ children }) => <h3 className="text-base font-semibold pt-1">{children}</h3>,
          h2: ({ children }) => <h4 className="text-sm font-semibold pt-1">{children}</h4>,
          h3: ({ children }) => <h5 className="text-sm font-semibold pt-0.5">{children}</h5>,
          blockquote: ({ children }) => (
            <blockquote className="border-l-2 border-border pl-3 text-muted-foreground italic">
              {children}
            </blockquote>
          ),
          code: ({ className, children, ...props }) => {
            const isBlock = Boolean(className);
            if (isBlock) {
              return (
                <code
                  className="block rounded-md bg-muted p-2.5 text-xs font-mono overflow-x-auto"
                  {...props}
                >
                  {children}
                </code>
              );
            }
            return (
              <code className="rounded bg-muted px-1 py-0.5 text-[0.85em] font-mono" {...props}>
                {children}
              </code>
            );
          },
          pre: ({ children }) => <pre className="my-1.5 overflow-x-auto">{children}</pre>,
          a: ({ href, children }) => (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="underline underline-offset-2 text-primary hover:opacity-80"
            >
              {children}
            </a>
          ),
        }}
      >
        {content}
      </Markdown>
    </div>
  );
}

function ReasoningTrail({
  tools,
  memoryUsed,
  open,
  onToggle,
}: {
  tools: ToolTraceItem[];
  memoryUsed: MemoryNoteItem[];
  open: boolean;
  onToggle: () => void;
}) {
  const stepCount = tools.length + (memoryUsed.length > 0 ? 1 : 0);
  if (stepCount === 0) return null;

  const hasRunning = tools.some((t) => t.status === "running");
  const savedMemoryTools = tools.filter((t) => t.name === "save_memory");

  return (
    <div className="mt-2.5 rounded-md border border-border bg-background/80 text-xs">
      <button
        type="button"
        onClick={onToggle}
        className="w-full flex items-center justify-between gap-2 px-3 py-2 text-left hover:bg-muted/50 transition-colors cursor-pointer"
      >
        <span className="flex items-center gap-1.5 font-medium text-muted-foreground">
          {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
          <span>Reasoning trail</span>
          <span className="rounded-full bg-secondary px-2 py-0.5 text-[11px] font-medium text-secondary-foreground">
            {stepCount} {stepCount === 1 ? "step" : "steps"}
          </span>
          {hasRunning && (
            <span className="inline-flex items-center gap-1 text-primary font-normal">
              <Loader2 className="h-3 w-3 animate-spin" />
              Running tool...
            </span>
          )}
        </span>
        {savedMemoryTools.length > 0 && (
          <Badge variant="success" className="gap-1 text-[10px]">
            <BookmarkCheck className="h-3 w-3" />
            Memory saved
          </Badge>
        )}
      </button>

      {open && (
        <div className="border-t border-border px-3 py-2.5 space-y-2.5">
          {memoryUsed.length > 0 && (
            <div className="rounded border border-sky-200 bg-sky-50/70 p-2.5 space-y-1">
              <div className="flex items-center gap-1.5 font-medium text-sky-900">
                <Brain className="h-3.5 w-3.5" />
                <span>Memory read ({memoryUsed.length})</span>
              </div>
              <ul className="space-y-1 pl-5 list-disc text-sky-950">
                {memoryUsed.map((note) => (
                  <li key={note.id}>
                    <span>{note.note}</span>
                    <span className="ml-1.5 text-[10px] text-sky-700">
                      ({note.created_at.slice(0, 10)})
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {tools.map((tc) => {
            const isSaveMemory = tc.name === "save_memory";
            const savedNoteText = isSaveMemory ? String(tc.args.note ?? "") : "";
            return (
              <div
                key={tc.id}
                className={
                  isSaveMemory
                    ? "rounded border border-emerald-300 bg-emerald-50/70 p-2.5 space-y-1.5"
                    : "rounded border border-border bg-card p-2.5 space-y-1.5"
                }
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 font-mono font-semibold text-foreground">
                    {isSaveMemory ? (
                      <BookmarkCheck className="h-3.5 w-3.5 text-emerald-700" />
                    ) : (
                      <Wrench className="h-3.5 w-3.5 text-muted-foreground" />
                    )}
                    <span>{tc.name}</span>
                    {isSaveMemory && (
                      <Badge variant="success" className="font-sans text-[10px]">
                        Saved memory note
                      </Badge>
                    )}
                  </span>
                  {tc.status === "running" ? (
                    <Badge variant="warning" className="gap-1 text-[10px]">
                      <Loader2 className="h-2.5 w-2.5 animate-spin" />
                      Running
                    </Badge>
                  ) : (
                    <Badge variant="outline" className="text-[10px]">
                      Done
                    </Badge>
                  )}
                </div>

                {isSaveMemory && savedNoteText ? (
                  <p className="rounded bg-white/80 border border-emerald-200 px-2 py-1 text-emerald-950 font-medium">
                    "{savedNoteText}"
                  </p>
                ) : (
                  <pre className="rounded bg-muted/70 p-2 text-[11px] font-mono overflow-x-auto text-foreground/90">
                    {JSON.stringify(tc.args ?? {}, null, 2)}
                  </pre>
                )}

                {tc.summary && (
                  <p className="text-muted-foreground leading-snug">
                    <span className="font-medium text-foreground">Result:</span> {tc.summary}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function ProposalCard({
  proposal,
  compact = false,
}: {
  proposal: {
    id: number;
    kind: string;
    status: string;
    details: Record<string, unknown>;
    created_at: string;
    decided_at?: string | null;
  };
  compact?: boolean;
}) {
  const decision = useProposalDecision();
  const [feedback, setFeedback] = useState<string | null>(null);
  const details = proposal.details ?? {};

  const handleDecision = async (action: "approve" | "reject") => {
    setFeedback(null);
    try {
      await decision.mutateAsync({ id: proposal.id, decision: action });
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 409) {
          setFeedback("Already decided; refreshed latest status.");
          return;
        }
        if (err.status === 404) {
          setFeedback("Proposal not found (may have been removed).");
          return;
        }
      }
      setFeedback(err instanceof Error ? err.message : "Failed to update proposal.");
    }
  };

  const blocks = Array.isArray(details.blocks) ? (details.blocks as FocusPlanBlockPayload[]) : [];
  const target = String(details.target ?? "");
  const maxMinutes = Number(details.max_minutes_per_day ?? 0);
  const note = String(details.note ?? "");
  const planDay = String(details.day ?? "");

  return (
    <div
      className={`rounded-md border border-border bg-card ${compact ? "p-3" : "p-3.5"} space-y-2.5 text-xs`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="space-y-0.5">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="font-semibold text-foreground">
              {proposal.kind === "app_limit" ? "App Limit" : "Focus Plan"} #{proposal.id}
            </span>
            <Badge variant={statusBadgeVariant(proposal.status)}>{proposal.status}</Badge>
          </div>
          <p className="text-[11px] text-muted-foreground">
            Created {proposal.created_at.slice(0, 16).replace("T", " ")}
          </p>
        </div>
      </div>

      {proposal.kind === "app_limit" ? (
        <div className="rounded bg-secondary/50 p-2.5 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-muted-foreground">Target</span>
            <span className="font-mono font-medium text-foreground">{target || "-"}</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-muted-foreground">Daily cap</span>
            <span className="font-medium text-foreground">{maxMinutes} min / day</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-muted-foreground">Days</span>
            <Badge variant="outline">{formatDaysLabel(details.days)}</Badge>
          </div>
          {note && <p className="text-muted-foreground pt-0.5">{note}</p>}
        </div>
      ) : (
        <div className="rounded bg-secondary/50 p-2.5 space-y-2">
          {planDay && (
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground">Day</span>
              <span className="font-medium text-foreground">{planDay}</span>
            </div>
          )}
          {note && <p className="text-muted-foreground">{note}</p>}
          {blocks.length > 0 && (
            <ol className="space-y-1">
              {blocks.map((b, i) => (
                <li
                  key={`${b.start}-${i}`}
                  className="flex items-center justify-between gap-2 rounded bg-background px-2 py-1 border border-border/60"
                >
                  <span className="flex items-center gap-1.5 font-mono text-[11px] shrink-0">
                    <Clock className="h-3 w-3 text-muted-foreground" />
                    {b.start.slice(11, 16)}–{b.end.slice(11, 16)}
                  </span>
                  <span className="truncate text-foreground">{b.label || b.category}</span>
                  <Badge variant="secondary" className="text-[10px] shrink-0">
                    {b.category}
                  </Badge>
                </li>
              ))}
            </ol>
          )}
        </div>
      )}

      {proposal.status === "pending" ? (
        <div className="flex items-center gap-2">
          <Button
            size="sm"
            onClick={() => void handleDecision("approve")}
            disabled={decision.isPending}
            className="flex-1"
          >
            <Check className="h-3.5 w-3.5" />
            Approve
          </Button>
          <Button
            size="sm"
            variant="outline"
            onClick={() => void handleDecision("reject")}
            disabled={decision.isPending}
            className="flex-1"
          >
            <X className="h-3.5 w-3.5" />
            Reject
          </Button>
        </div>
      ) : (
        proposal.decided_at && (
          <p className="text-[11px] text-muted-foreground">
            {proposal.status === "approved" ? "Approved" : "Rejected"} at{" "}
            {proposal.decided_at.slice(0, 16).replace("T", " ")}
          </p>
        )
      )}

      {feedback && (
        <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1">
          {feedback}
        </p>
      )}
    </div>
  );
}

function ProposalsPanel({
  proposals,
  isLoading,
  isError,
  onRefresh,
}: {
  proposals: ProposalPublic[];
  isLoading: boolean;
  isError: boolean;
  onRefresh: () => void;
}) {
  const pendingCount = proposals.filter((p) => p.status === "pending").length;

  return (
    <Card className="h-fit lg:sticky lg:top-6">
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <CardTitle>Proposals</CardTitle>
            {pendingCount > 0 && <Badge variant="warning">{pendingCount} pending</Badge>}
          </div>
          <Button size="sm" variant="outline" onClick={onRefresh} title="Refresh proposals">
            <RefreshCw className="h-3.5 w-3.5" />
          </Button>
        </div>
      </CardHeader>
      <CardContent className="space-y-2.5 max-h-[calc(100vh-14rem)] overflow-y-auto">
        {isLoading ? (
          <p className="text-xs text-muted-foreground py-4 text-center">Loading proposals...</p>
        ) : isError ? (
          <p className="text-xs text-rose-700 py-4 text-center">
            Could not load proposals from backend.
          </p>
        ) : proposals.length === 0 ? (
          <p className="text-xs text-muted-foreground py-4 text-center">
            No proposals yet. Ask the agent to plan your day or cap an app.
          </p>
        ) : (
          proposals.map((p) => <ProposalCard key={p.id} proposal={p} compact />)
        )}
      </CardContent>
    </Card>
  );
}

export default function Chat() {
  const [threadId, setThreadId] = useState<string>(loadInitialThreadId);
  const [messages, setMessages] = useState<ChatMessage[]>(() => loadSavedMessages(threadId));
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [showScrollBottom, setShowScrollBottom] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const scrollBoxRef = useRef<HTMLDivElement | null>(null);
  const autoFollowRef = useRef(true);
  const hydratedThreadRef = useRef<string | null>(null);

  const proposalsQuery = useProposals();
  const threadHistoryQuery = useThreadMessages(threadId, !isStreaming);
  const liveProposalsById = useMemo(() => {
    const map = new Map<number, ProposalPublic>();
    for (const p of proposalsQuery.data?.proposals ?? []) {
      map.set(p.id, p);
    }
    return map;
  }, [proposalsQuery.data]);

  useEffect(() => {
    if (
      isStreaming ||
      hydratedThreadRef.current === threadId ||
      !threadHistoryQuery.data ||
      threadHistoryQuery.data.thread_id !== threadId
    ) {
      return;
    }
    hydratedThreadRef.current = threadId;
    if (threadHistoryQuery.data.messages.length > 0) {
      setMessages(mapHistoryMessages(threadHistoryQuery.data.messages));
    }
  }, [threadId, isStreaming, threadHistoryQuery.data]);

  useEffect(() => {
    saveThreadMessages(threadId, messages);
  }, [threadId, messages]);

  useEffect(() => {
    const box = scrollBoxRef.current;
    if (!box || !autoFollowRef.current) return;
    box.scrollTop = box.scrollHeight;
  }, [messages]);

  const handleScroll = () => {
    const box = scrollBoxRef.current;
    if (!box) return;
    const distance = box.scrollHeight - box.scrollTop - box.clientHeight;
    const nearBottom = distance <= 48;
    autoFollowRef.current = nearBottom;
    setShowScrollBottom(!nearBottom);
  };

  const scrollToBottom = () => {
    const box = scrollBoxRef.current;
    if (!box) return;
    autoFollowRef.current = true;
    setShowScrollBottom(false);
    box.scrollTop = box.scrollHeight;
  };

  const handleNewChat = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    const next = createThreadId();
    try {
      localStorage.setItem(THREAD_STORAGE_KEY, next);
    } catch {
      // Ignore storage failures cleanly.
    }
    setThreadId(next);
    hydratedThreadRef.current = null;
    setMessages([]);
    setIsStreaming(false);
    autoFollowRef.current = true;
    setShowScrollBottom(false);
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const updateAssistantMessage = (
    assistantId: string,
    updater: (msg: ChatMessage) => ChatMessage,
  ) => {
    setMessages((prev) => prev.map((m) => (m.id === assistantId ? updater(m) : m)));
  };

  const sendMessage = async (rawPrompt: string) => {
    const text = rawPrompt.trim();
    if (!text || isStreaming) return;

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: text,
      tools: [],
      memoryUsed: [],
      proposals: [],
      trailOpen: false,
    };
    const assistantId = `asst-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      streaming: true,
      retryPrompt: text,
      tools: [],
      memoryUsed: [],
      proposals: [],
      trailOpen: true,
    };

    autoFollowRef.current = true;
    setShowScrollBottom(false);
    setInput("");
    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        { message: text, thread_id: threadId },
        (ev) => {
          if (ev.event === "token") {
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              content: m.content + ev.data.text,
            }));
          } else if (ev.event === "tool_call") {
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              tools: [
                ...m.tools,
                {
                  id: ev.data.id || `${ev.data.name}-${m.tools.length}`,
                  name: ev.data.name,
                  args: ev.data.args ?? {},
                  status: "running",
                },
              ],
            }));
          } else if (ev.event === "tool_result") {
            updateAssistantMessage(assistantId, (m) => {
              let matched = false;
              const nextTools = m.tools.map((tc) => {
                if (!matched && tc.id === ev.data.tool_call_id) {
                  matched = true;
                  return { ...tc, status: "done" as const, summary: ev.data.summary };
                }
                return tc;
              });
              if (!matched) {
                const idx = nextTools.findIndex(
                  (tc) => tc.name === ev.data.name && tc.status === "running",
                );
                if (idx >= 0) {
                  nextTools[idx] = {
                    ...nextTools[idx],
                    status: "done",
                    summary: ev.data.summary,
                  };
                }
              }
              return { ...m, tools: nextTools };
            });
          } else if (ev.event === "memory_used") {
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              memoryUsed: ev.data.notes ?? [],
            }));
          } else if (ev.event === "proposal") {
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              proposals: [...m.proposals, ev.data],
            }));
            void proposalsQuery.refetch();
          } else if (ev.event === "done") {
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              content: m.content || ev.data.answer || "",
              streaming: false,
              trailOpen: false,
            }));
          } else if (ev.event === "error") {
            const errInfo = formatErrorBanner(ev.data.message);
            updateAssistantMessage(assistantId, (m) => ({
              ...m,
              streaming: false,
              trailOpen: false,
              error: errInfo,
            }));
          }
        },
        controller.signal,
      );
      // Ensure streaming flag clears if stream closes without explicit done frame.
      updateAssistantMessage(assistantId, (m) =>
        m.streaming ? { ...m, streaming: false, trailOpen: false } : m,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        updateAssistantMessage(assistantId, (m) => ({
          ...m,
          streaming: false,
          stopped: true,
          trailOpen: false,
        }));
      } else {
        const errInfo = formatErrorBanner(err instanceof Error ? err.message : String(err));
        updateAssistantMessage(assistantId, (m) => ({
          ...m,
          streaming: false,
          trailOpen: false,
          error: errInfo,
        }));
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void sendMessage(input);
  };

  return (
    <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px] items-start">
      <Card className="flex flex-col h-[calc(100vh-9.5rem)] min-h-[540px]">
        <CardHeader className="border-b border-border py-3.5 px-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="space-y-0.5">
              <CardTitle className="text-base">Productivity Assistant</CardTitle>
              <p className="text-xs text-muted-foreground font-mono">
                Thread {threadId.slice(0, 8)}
              </p>
            </div>
            <Button
              size="sm"
              variant="outline"
              onClick={handleNewChat}
              className="gap-1.5"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" />
              New chat
            </Button>
          </div>
        </CardHeader>

        <div
          ref={scrollBoxRef}
          onScroll={handleScroll}
          className="flex-1 overflow-y-auto p-5 space-y-4 relative"
        >
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center max-w-lg mx-auto space-y-4">
              <div className="space-y-1.5">
                <h3 className="text-base font-semibold">Ask about your activity & schedule</h3>
                <p className="text-sm text-muted-foreground">
                  Answers use precomputed metrics from your local database. Actions require your approval.
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-2">
                {SUGGESTED_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    disabled={isStreaming}
                    onClick={() => void sendMessage(prompt)}
                    className="rounded-full border border-border bg-secondary/60 px-3.5 py-1.5 text-xs font-medium text-foreground hover:bg-secondary transition-colors cursor-pointer disabled:opacity-50"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
              >
                {msg.role === "user" ? (
                  <div className="max-w-[80%] rounded-lg bg-primary text-primary-foreground px-4 py-2.5 text-sm whitespace-pre-wrap">
                    {msg.content}
                  </div>
                ) : (
                  <div className="w-full max-w-[92%] rounded-lg border border-border bg-secondary/25 px-4 py-3 space-y-2.5">
                    {msg.content ? (
                      <AssistantMarkdown content={msg.content} />
                    ) : msg.streaming ? (
                      <div className="flex items-center gap-2 text-xs text-muted-foreground">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        <span>Thinking...</span>
                      </div>
                    ) : null}

                    {msg.stopped && (
                      <p className="text-[11px] text-muted-foreground italic">
                        Generation stopped by user.
                      </p>
                    )}

                    {msg.proposals.length > 0 && (
                      <div className="space-y-2 pt-1">
                        {msg.proposals.map((prop) => {
                          const synced = liveProposalsById.get(prop.proposal_id);
                          return (
                            <ProposalCard
                              key={prop.proposal_id}
                              proposal={
                                synced
                                  ? synced
                                  : {
                                      id: prop.proposal_id,
                                      kind: prop.kind,
                                      status: prop.status,
                                      details: prop.details,
                                      created_at: prop.created_at,
                                    }
                              }
                            />
                          );
                        })}
                      </div>
                    )}

                    <ReasoningTrail
                      tools={msg.tools}
                      memoryUsed={msg.memoryUsed}
                      open={msg.trailOpen}
                      onToggle={() =>
                        updateAssistantMessage(msg.id, (m) => ({
                          ...m,
                          trailOpen: !m.trailOpen,
                        }))
                      }
                    />

                    {msg.error && (
                      <div className="rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900 space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-start gap-2">
                            {msg.error.raw ? (
                              <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5 text-rose-700" />
                            ) : (
                              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5 text-rose-700" />
                            )}
                            <div className="space-y-0.5">
                              <p className="font-medium">{msg.error.friendly}</p>
                              {msg.error.raw && (
                                <p className="text-[11px] text-rose-700/80 break-all">
                                  {msg.error.raw}
                                </p>
                              )}
                            </div>
                          </div>
                          {msg.retryPrompt && !isStreaming && (
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => void sendMessage(msg.retryPrompt!)}
                              className="shrink-0 bg-white"
                            >
                              <RotateCcw className="h-3 w-3" />
                              Retry
                            </Button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        <div className="border-t border-border p-3.5 space-y-2">
          {showScrollBottom && (
            <div className="flex justify-center">
              <Button size="sm" variant="secondary" onClick={scrollToBottom}>
                Jump to bottom
              </Button>
            </div>
          )}

          <form onSubmit={handleSubmit} className="flex items-end gap-2">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendMessage(input);
                }
              }}
              placeholder={
                isStreaming
                  ? "Streaming response..."
                  : "Ask about usage, focus patterns, past sessions, or plan your day..."
              }
              disabled={isStreaming}
              rows={2}
              className="flex-1 resize-none rounded-md border border-border bg-background px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
            />
            {isStreaming ? (
              <Button
                type="button"
                variant="outline"
                onClick={handleStop}
                className="h-10 px-4"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </Button>
            ) : (
              <Button type="submit" disabled={!input.trim()} className="h-10 px-4">
                <Send className="h-3.5 w-3.5" />
                Send
              </Button>
            )}
          </form>
        </div>
      </Card>

      <ProposalsPanel
        proposals={proposalsQuery.data?.proposals ?? []}
        isLoading={proposalsQuery.isLoading}
        isError={proposalsQuery.isError}
        onRefresh={() => void proposalsQuery.refetch()}
      />
    </div>
  );
}
