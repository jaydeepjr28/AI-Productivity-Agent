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

async function postJson<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    throw new ApiError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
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
    },
  });
}
