import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { components, operations } from "./schema";

export type HealthResponse = components["schemas"]["HealthResponse"];
export type UsageResponse = components["schemas"]["UsageResponse"];
export type UsageBucket = components["schemas"]["UsageBucket"];
export type SessionsResponse = components["schemas"]["SessionsResponse"];
export type SessionPublic = components["schemas"]["SessionPublic"];
export type GoalsProgressResponse = components["schemas"]["GoalsProgressResponse"];
export type GoalProgress = components["schemas"]["GoalProgress"];
export type ProposalPublic = components["schemas"]["ProposalPublic"];
export type ProposalsResponse = components["schemas"]["ProposalsResponse"];
export type ProposalDecisionResponse = components["schemas"]["ProposalDecisionResponse"];
export type ChatRequest = components["schemas"]["ChatRequest"];
export type ThreadMessagesResponse = components["schemas"]["ThreadMessagesResponse"];
export type ThreadMessagePublic = components["schemas"]["ThreadMessagePublic"];
export type PlansResponse = components["schemas"]["PlansResponse"];
export type ApprovedPlanPublic = components["schemas"]["ApprovedPlanPublic"];
export type PlanAdherenceResponse = components["schemas"]["PlanAdherenceResponse"];
export type PatternsResponse = components["schemas"]["PatternsResponse"];
export type MemoryNotePublic = components["schemas"]["MemoryNotePublic"];
export type MemoryListResponse = components["schemas"]["MemoryListResponse"];
export type MemoryEventPublic = components["schemas"]["MemoryEventPublic"];
export type MemoryEventsResponse = components["schemas"]["MemoryEventsResponse"];
export type MemoryRevertResponse = components["schemas"]["MemoryRevertResponse"];
export type MemoryCreateRequest = components["schemas"]["MemoryCreateRequest"];
export type MemoryUpdateRequest = components["schemas"]["MemoryUpdateRequest"];
export type ReflectionRunResult = components["schemas"]["ReflectionRunResult"];
export type ReflectionRunsResponse = components["schemas"]["ReflectionRunsResponse"];
export type PlanDayResponse = components["schemas"]["PlanDayResponse"];
export type ReviewQueueItem = components["schemas"]["ReviewQueueItem"];
export type ReviewQueueResponse = components["schemas"]["ReviewQueueResponse"];
export type ReviewStatsResponse = components["schemas"]["ReviewStatsResponse"];
export type ReviewCorrectionResponse = components["schemas"]["ReviewCorrectionResponse"];
export type ReviewUndoResponse = components["schemas"]["ReviewUndoResponse"];
export type ClassifierEvalEndpointResponse = components["schemas"]["ClassifierEvalEndpointResponse"];
export type AgentEvalEndpointResponse = components["schemas"]["AgentEvalEndpointResponse"];
export type AgentEvalQuestionResult = components["schemas"]["AgentEvalQuestionResult"];
export type ReflectionEvalEndpointResponse = components["schemas"]["ReflectionEvalEndpointResponse"];
export type ChatSSEEventDoc =
  operations["chat_chat_post"]["responses"]["200"]["content"]["text/event-stream"];

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const API_BASE = "/api";

async function parseErrorDetail(res: Response): Promise<string> {
  const text = await res.text().catch(() => "");
  if (!text) return `Request failed (${res.status})`;
  try {
    const json = JSON.parse(text) as { detail?: string };
    if (typeof json.detail === "string" && json.detail) return json.detail;
  } catch {
    // raw text fallback
  }
  return text;
}

async function fetchJson<T>(path: string, params?: Record<string, string | undefined>): Promise<T> {
  const url = new URL(`${API_BASE}${path}`, window.location.origin);
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined) {
        url.searchParams.set(k, v);
      }
    }
  }
  const res = await fetch(url.pathname + url.search);
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

async function requestJson<T>(
  method: "POST" | "PATCH" | "DELETE",
  path: string,
  body?: unknown,
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

async function postJson<T>(path: string, body?: unknown): Promise<T> {
  return requestJson<T>("POST", path, body);
}

export function toLocalDateStr(d: Date): string {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

export function shiftDate(dateStr: string, deltaDays: number): string {
  const [y, m, d] = dateStr.split("-").map(Number);
  const dt = new Date(y, m - 1, d + deltaDays);
  return toLocalDateStr(dt);
}

export function useAvailableDateRange() {
  const today = toLocalDateStr(new Date());

  return useQuery({
    queryKey: ["health"],
    queryFn: async () => {
      const res = await fetchJson<HealthResponse>("/health");
      return {
        minDay: res.min_day ?? today,
        maxDay: res.max_day ?? today,
        hasAnyData: res.session_count > 0,
      };
    },
    staleTime: 60_000,
  });
}

export function useUsage(
  start: string,
  end: string,
  groupBy: "category" | "app" | "tab" | "day",
  enabled = true,
) {
  return useQuery({
    queryKey: ["usage", start, end, groupBy],
    queryFn: () => fetchJson<UsageResponse>("/usage", { start, end, group_by: groupBy }),
    enabled,
  });
}

export function useSessions(day: string, enabled = true) {
  return useQuery({
    queryKey: ["sessions", day],
    queryFn: () => fetchJson<SessionsResponse>("/sessions", { day }),
    enabled,
  });
}

export function useGoalsProgress(day: string, enabled = true) {
  return useQuery({
    queryKey: ["goals-progress", day],
    queryFn: () => fetchJson<GoalsProgressResponse>("/goals/progress", { day }),
    enabled,
  });
}

export function useProposals() {
  return useQuery({
    queryKey: ["proposals"],
    queryFn: () => fetchJson<ProposalsResponse>("/proposals"),
  });
}

export function useProposalDecision() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, decision }: { id: number; decision: "approve" | "reject" }) =>
      postJson<ProposalDecisionResponse>(`/proposals/${id}/${decision}`),
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ["proposals"] });
      void queryClient.invalidateQueries({ queryKey: ["plans"] });
      void queryClient.invalidateQueries({ queryKey: ["plan-adherence"] });
    },
  });
}

export function useThreadMessages(threadId: string, enabled = true) {
  return useQuery({
    queryKey: ["thread-messages", threadId],
    queryFn: () => fetchJson<ThreadMessagesResponse>(`/chat/threads/${encodeURIComponent(threadId)}/messages`),
    enabled: enabled && Boolean(threadId),
    staleTime: 0,
  });
}

export function usePlans(day: string, enabled = true) {
  return useQuery({
    queryKey: ["plans", day],
    queryFn: () => fetchJson<PlansResponse>("/plans", { day }),
    enabled,
  });
}

export function usePlanAdherence(day: string, enabled = true) {
  return useQuery({
    queryKey: ["plan-adherence", day],
    queryFn: () => fetchJson<PlanAdherenceResponse>("/plans/adherence", { day }),
    enabled,
  });
}

export function usePatterns(start?: string, end?: string, enabled = true) {
  return useQuery({
    queryKey: ["patterns", start, end],
    queryFn: () => fetchJson<PatternsResponse>("/patterns", { start, end }),
    enabled,
  });
}

export function useMemoryNotes(status?: "active" | "archived") {
  return useQuery({
    queryKey: ["memory-notes", status ?? "all"],
    queryFn: () => fetchJson<MemoryListResponse>("/memory", status ? { status } : undefined),
  });
}

export function useMemoryEvents(limit = 50) {
  return useQuery({
    queryKey: ["memory-events", limit],
    queryFn: () => fetchJson<MemoryEventsResponse>("/memory/events", { limit: String(limit) }),
  });
}

function invalidateMemoryQueries(queryClient: ReturnType<typeof useQueryClient>) {
  void queryClient.invalidateQueries({ queryKey: ["memory-notes"] });
  void queryClient.invalidateQueries({ queryKey: ["memory-events"] });
}

export function useCreateMemory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: MemoryCreateRequest) => postJson<MemoryNotePublic>("/memory", payload),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function useUpdateMemory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, payload }: { id: number; payload: MemoryUpdateRequest }) =>
      requestJson<MemoryNotePublic>("PATCH", `/memory/${id}`, payload),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function usePinMemory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ id, pinned }: { id: number; pinned: boolean }) =>
      postJson<MemoryNotePublic>(`/memory/${id}/pin`, { pinned }),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function useArchiveMemory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => postJson<MemoryNotePublic>(`/memory/${id}/archive`),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function useDeleteMemory() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => requestJson<MemoryNotePublic>("DELETE", `/memory/${id}`),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function useRevertMemoryEvent() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (eventId: number) => postJson<MemoryRevertResponse>(`/memory/events/${eventId}/revert`),
    onSuccess: () => invalidateMemoryQueries(queryClient),
  });
}

export function useReflectionRuns(limit = 10) {
  return useQuery({
    queryKey: ["reflect-runs", limit],
    queryFn: () => fetchJson<ReflectionRunsResponse>("/reflect/runs", { limit: String(limit) }),
  });
}

export function useRunReflection() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ day, force = false }: { day?: string; force?: boolean }) => {
      const sp = new URLSearchParams();
      if (day) sp.set("day", day);
      if (force) sp.set("force", "true");
      const qs = sp.toString();
      return postJson<ReflectionRunResult>(`/reflect${qs ? `?${qs}` : ""}`);
    },
    onSuccess: () => {
      invalidateMemoryQueries(queryClient);
      void queryClient.invalidateQueries({ queryKey: ["reflect-runs"] });
    },
  });
}

export function useGenerateDayPlan() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (day?: string) => {
      const qs = day ? `?day=${encodeURIComponent(day)}` : "";
      return postJson<PlanDayResponse>(`/plans/propose${qs}`);
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["proposals"] });
      void queryClient.invalidateQueries({ queryKey: ["plans"] });
    },
  });
}

export function useReviewQueue(options?: { mode?: "queue" | "all"; day?: string }) {
  const mode = options?.mode ?? "queue";
  const day = options?.day ?? "";
  return useQuery({
    queryKey: ["review-queue", mode, day],
    queryFn: () => {
      const params = new URLSearchParams();
      params.set("mode", mode);
      if (day) params.set("day", day);
      return fetchJson<ReviewQueueResponse>(`/review/queue?${params.toString()}`);
    },
  });
}

export function useReviewStats() {
  return useQuery({
    queryKey: ["review-stats"],
    queryFn: () => fetchJson<ReviewStatsResponse>("/review/stats"),
  });
}

function invalidateReviewQueries(queryClient: ReturnType<typeof useQueryClient>) {
  void queryClient.invalidateQueries({ queryKey: ["review-queue"] });
  void queryClient.invalidateQueries({ queryKey: ["review-stats"] });
  void queryClient.invalidateQueries({ queryKey: ["sessions"] });
  void queryClient.invalidateQueries({ queryKey: ["usage"] });
  void queryClient.invalidateQueries({ queryKey: ["goals-progress"] });
  void queryClient.invalidateQueries({ queryKey: ["evals-classifier"] });
}

export function useSubmitReviewCorrection() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ sessionId, correctedCategory }: { sessionId: number; correctedCategory: string }) =>
      postJson<ReviewCorrectionResponse>(`/review/${sessionId}`, { corrected_category: correctedCategory }),
    onSuccess: () => invalidateReviewQueries(queryClient),
  });
}

export function useUndoReviewCorrection() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => postJson<ReviewUndoResponse>("/review/undo"),
    onSuccess: () => invalidateReviewQueries(queryClient),
  });
}

export function useClassifierEval() {
  return useQuery({
    queryKey: ["evals-classifier"],
    queryFn: () => fetchJson<ClassifierEvalEndpointResponse>("/evals/classifier"),
  });
}

export function useAgentEval() {
  return useQuery({
    queryKey: ["evals-agent"],
    queryFn: () => fetchJson<AgentEvalEndpointResponse>("/evals/agent"),
  });
}

export function useReflectionEval() {
  return useQuery({
    queryKey: ["evals-reflection"],
    queryFn: () => fetchJson<ReflectionEvalEndpointResponse>("/evals/reflection"),
  });
}
