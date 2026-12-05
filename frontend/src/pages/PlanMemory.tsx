import { useEffect, useMemo, useState, type FormEvent } from "react";
import {
  AlertCircle,
  Archive,
  Brain,
  Calendar,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Edit3,
  History,
  Loader2,
  Pin,
  PinOff,
  Plus,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import {
  ApiError,
  shiftDate,
  useArchiveMemory,
  useAvailableDateRange,
  useCreateMemory,
  useDeleteMemory,
  useGenerateDayPlan,
  useMemoryEvents,
  useMemoryNotes,
  usePatterns,
  usePinMemory,
  usePlanAdherence,
  useProposals,
  useReflectionRuns,
  useRevertMemoryEvent,
  useRunReflection,
  useSessions,
  useUpdateMemory,
  type MemoryEventPublic,
  type MemoryNotePublic,
  type PlanDayResponse,
  type ProposalPublic,
  type ReflectionRunResult,
} from "@/api/client";
import {
  Badge,
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Progress,
  Skeleton,
} from "@/components/ui";
import { ProposalCard } from "./Chat";
import { formatClock, formatDuration, getCategoryMeta, minutesFromMidnight } from "./Today";

function formatEvidenceLabel(ev: Record<string, unknown> | null | undefined): string | null {
  if (!ev || typeof ev !== "object") return null;
  const metric = ev.metric ? String(ev.metric) : "";
  const val = ev.value !== undefined && ev.value !== null ? String(ev.value) : "";
  if (!metric && !val) return null;
  const range = ev.range ? String(ev.range) : "";
  const days = ev.sample_days ? `${ev.sample_days}d` : "";
  const compMetric = ev.comparison_metric ? String(ev.comparison_metric) : "";
  const compVal = ev.comparison_value !== undefined && ev.comparison_value !== null ? String(ev.comparison_value) : "";

  const left = compMetric ? `${metric}=${val} vs ${compMetric}=${compVal}` : `${metric}=${val}`;
  const meta = [range, days].filter(Boolean).join(", ");
  return meta ? `${left} (${meta})` : left;
}

function summarizeSnapshot(snap: Record<string, unknown> | null | undefined): string {
  if (!snap) return "(none)";
  const note = String(snap.note ?? "");
  const status = String(snap.status ?? "");
  const pinned = snap.pinned ? "pinned" : "";
  const bits = [note ? `"${note}"` : "", status, pinned].filter(Boolean);
  return bits.join(" · ") || "(empty)";
}

export default function PlanMemory() {
  const rangeQuery = useAvailableDateRange();
  const minDay = rangeQuery.data?.minDay;
  const maxDay = rangeQuery.data?.maxDay;

  const [selectedDay, setSelectedDay] = useState<string | null>(null);
  useEffect(() => {
    if (maxDay && selectedDay === null) {
      setSelectedDay(maxDay);
    }
  }, [maxDay, selectedDay]);

  const activeDay = selectedDay ?? maxDay ?? "";
  const hasRange = Boolean(activeDay);

  const adherenceQuery = usePlanAdherence(activeDay, hasRange);
  const sessionsQuery = useSessions(activeDay, hasRange);
  const patternsQuery = usePatterns(undefined, undefined, hasRange);
  const runsQuery = useReflectionRuns(10);
  const proposalsQuery = useProposals();

  const [memFilter, setMemFilter] = useState<"active" | "archived" | "all">("active");
  const memoryQuery = useMemoryNotes(memFilter === "all" ? undefined : memFilter);
  const eventsQuery = useMemoryEvents(40);

  const createMemory = useCreateMemory();
  const updateMemory = useUpdateMemory();
  const pinMemory = usePinMemory();
  const archiveMemory = useArchiveMemory();
  const deleteMemory = useDeleteMemory();
  const revertEvent = useRevertMemoryEvent();
  const runReflection = useRunReflection();
  const generatePlan = useGenerateDayPlan();

  const [lastReflectBanner, setLastReflectBanner] = useState<ReflectionRunResult | null>(null);
  const [reflectError, setReflectError] = useState<string | null>(null);
  const [generatedPlan, setGeneratedPlan] = useState<PlanDayResponse | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);

  const [newNote, setNewNote] = useState("");
  const [newKind, setNewKind] = useState<"preference" | "pattern" | "goal">("preference");
  const [newPinned, setNewPinned] = useState(false);
  const [memoryActionError, setMemoryActionError] = useState<string | null>(null);

  const [editingId, setEditingId] = useState<number | null>(null);
  const [editNoteText, setEditNoteText] = useState("");
  const [editKind, setEditKind] = useState<"preference" | "pattern" | "goal">("pattern");
  const [editConfidence, setEditConfidence] = useState("0.8");

  const liveProposal = useMemo<ProposalPublic | null>(() => {
    if (!generatedPlan) return null;
    const match = proposalsQuery.data?.proposals.find((p) => p.id === generatedPlan.proposal.id);
    return match ?? generatedPlan.proposal;
  }, [generatedPlan, proposalsQuery.data]);

  const canStepPrev = Boolean(minDay && activeDay && activeDay > minDay);
  const canStepNext = Boolean(maxDay && activeDay && activeDay < maxDay);

  const handleTriggerReflection = async (force = false) => {
    setReflectError(null);
    try {
      const res = await runReflection.mutateAsync({ day: activeDay || undefined, force });
      setLastReflectBanner(res);
    } catch (err) {
      setReflectError(err instanceof Error ? err.message : "Failed to run reflection.");
    }
  };

  const handlePlanDay = async () => {
    setPlanError(null);
    try {
      const res = await generatePlan.mutateAsync(activeDay || undefined);
      setGeneratedPlan(res);
    } catch (err) {
      setPlanError(err instanceof Error ? err.message : "Failed to generate daily plan proposal.");
    }
  };

  const handleAddNote = async (e: FormEvent) => {
    e.preventDefault();
    setMemoryActionError(null);
    if (!newNote.trim()) {
      setMemoryActionError("Note text is required.");
      return;
    }
    try {
      await createMemory.mutateAsync({
        note: newNote.trim(),
        kind: newKind,
        pinned: newPinned,
        confidence: 0.9,
      });
      setNewNote("");
      setNewPinned(false);
    } catch (err) {
      setMemoryActionError(err instanceof ApiError || err instanceof Error ? err.message : "Failed to save note.");
    }
  };

  const beginEdit = (n: MemoryNotePublic) => {
    setMemoryActionError(null);
    setEditingId(n.id);
    setEditNoteText(n.note);
    setEditKind((n.kind as "preference" | "pattern" | "goal") || "pattern");
    setEditConfidence(String(n.confidence));
  };

  const submitEdit = async (id: number) => {
    setMemoryActionError(null);
    const parsedConf = Number(editConfidence);
    try {
      await updateMemory.mutateAsync({
        id,
        payload: {
          note: editNoteText.trim(),
          kind: editKind,
          confidence: Number.isFinite(parsedConf) ? Math.min(1, Math.max(0, parsedConf)) : 0.8,
        },
      });
      setEditingId(null);
    } catch (err) {
      setMemoryActionError(err instanceof Error ? err.message : "Failed to update note.");
    }
  };

  const handleRevert = async (ev: MemoryEventPublic) => {
    setMemoryActionError(null);
    try {
      await revertEvent.mutateAsync(ev.id);
    } catch (err) {
      setMemoryActionError(err instanceof Error ? err.message : "Failed to revert memory event.");
    }
  };

  const adh = adherenceQuery.data;
  const sessions = useMemo(
    () => (sessionsQuery.data?.sessions ?? []).filter((s) => s.category !== "idle"),
    [sessionsQuery.data],
  );
  const latestRun = runsQuery.data?.runs?.[0];
  const pat = patternsQuery.data;
  const mornAvg = Number(pat?.morning_vs_afternoon?.morning_focus_minutes ?? 0);
  const aftAvg = Number(pat?.morning_vs_afternoon?.afternoon_focus_minutes ?? 0);
  const beforeSwitch = Number(pat?.focus_before_switch?.median_minutes ?? 0);
  const switchRate = Number(pat?.switch_rate?.switches_per_hour ?? 0);

  return (
    <div className="space-y-6">
      {/* Top Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <Brain className="w-5 h-5 text-primary" />
            Plan &amp; Memory
          </h2>
          <p className="text-sm text-muted-foreground">
            Compare approved focus plans against actual sessions, curate long-term memory, and run nightly reflection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 mr-2">
            <Button
              variant="outline"
              size="icon"
              disabled={!canStepPrev}
              onClick={() => activeDay && setSelectedDay(shiftDate(activeDay, -1))}
              title="Previous day"
            >
              <ChevronLeft className="w-4 h-4" />
            </Button>
            <div className="flex items-center gap-2 rounded-md border border-input bg-card px-2.5 h-9">
              <Calendar className="w-4 h-4 text-muted-foreground" />
              <input
                type="date"
                aria-label="Select plan day"
                value={activeDay}
                min={minDay}
                max={maxDay}
                onChange={(e) => e.target.value && setSelectedDay(e.target.value)}
                className="bg-transparent text-sm outline-none"
              />
            </div>
            <Button
              variant="outline"
              size="icon"
              disabled={!canStepNext}
              onClick={() => activeDay && setSelectedDay(shiftDate(activeDay, 1))}
              title="Next day"
            >
              <ChevronRight className="w-4 h-4" />
            </Button>
          </div>

          <Button
            variant="outline"
            disabled={runReflection.isPending}
            onClick={() => void handleTriggerReflection(false)}
          >
            {runReflection.isPending ? (
              <Loader2 className="w-4 h-4 mr-1.5 animate-spin" />
            ) : (
              <RefreshCw className="w-4 h-4 mr-1.5" />
            )}
            Run reflection now
          </Button>
          <Button disabled={generatePlan.isPending} onClick={() => void handlePlanDay()}>
            {generatePlan.isPending ? (
              <Loader2 className="w-4 h-4 mr-1.5 animate-spin" />
            ) : (
              <Sparkles className="w-4 h-4 mr-1.5" />
            )}
            Plan my day
          </Button>
        </div>
      </div>

      {/* Reflection Status / Feedback & Generated Plan Proposal */}
      {(lastReflectBanner || latestRun || reflectError || planError || liveProposal) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Card>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-sm">Last Reflection Run</CardTitle>
                <div className="flex items-center gap-2">
                  {(lastReflectBanner?.already_ran || latestRun?.status === "skipped") && (
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={runReflection.isPending}
                      onClick={() => void handleTriggerReflection(true)}
                    >
                      Re-run (force)
                    </Button>
                  )}
                  <Badge
                    variant={
                      (lastReflectBanner?.status ?? latestRun?.status) === "completed"
                        ? "success"
                        : (lastReflectBanner?.status ?? latestRun?.status) === "failed"
                          ? "destructive"
                          : "secondary"
                    }
                  >
                    {lastReflectBanner?.status ?? latestRun?.status ?? "none"}
                  </Badge>
                </div>
              </div>
              <CardDescription>
                {lastReflectBanner
                  ? `Day ${lastReflectBanner.day} · Applied ${lastReflectBanner.applied_count}, Dropped ${lastReflectBanner.dropped_count}`
                  : latestRun
                    ? `Day ${latestRun.day} · Applied ${latestRun.applied_count}, Dropped ${latestRun.dropped_count} · ${latestRun.created_at.replace("T", " ")}`
                    : "No reflection runs recorded yet."}
              </CardDescription>
            </CardHeader>
            <CardContent className="text-xs space-y-2">
              {reflectError && (
                <div className="rounded bg-destructive/10 text-destructive px-2.5 py-2 flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{reflectError}</span>
                </div>
              )}
              {(lastReflectBanner?.summary || latestRun?.summary) && (
                <p className="text-foreground">{lastReflectBanner?.summary ?? latestRun?.summary}</p>
              )}
              {lastReflectBanner && (lastReflectBanner.dropped_changes ?? []).length > 0 && (
                <div className="rounded bg-amber-50 border border-amber-200 px-2.5 py-2 space-y-1 text-amber-900">
                  <div className="font-medium">Dropped during validation:</div>
                  {(lastReflectBanner.dropped_changes ?? []).map((d, i) => (
                    <div key={i}>• {String((d as { reason?: string }).reason ?? "validation rejected")}</div>
                  ))}
                </div>
              )}
              {!lastReflectBanner && latestRun && (latestRun.dropped_reasons ?? []).length > 0 && (
                <div className="rounded bg-amber-50 border border-amber-200 px-2.5 py-2 space-y-1 text-amber-900">
                  <div className="font-medium">Dropped reasons:</div>
                  {(latestRun.dropped_reasons ?? []).map((r, i) => (
                    <div key={i}>• {r}</div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">Behavioral Patterns (21-day window)</CardTitle>
              <CardDescription>
                {pat ? `${pat.start} to ${pat.end} (${pat.active_days} active days)` : "Loading pattern stats..."}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {patternsQuery.isLoading ? (
                <Skeleton className="h-16 w-full" />
              ) : pat ? (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="rounded bg-secondary/50 p-2">
                    <div className="text-muted-foreground">Morning focus</div>
                    <div className="text-base font-semibold tabular-nums">{mornAvg.toFixed(1)}m</div>
                  </div>
                  <div className="rounded bg-secondary/50 p-2">
                    <div className="text-muted-foreground">Afternoon focus</div>
                    <div className="text-base font-semibold tabular-nums">{aftAvg.toFixed(1)}m</div>
                  </div>
                  <div className="rounded bg-secondary/50 p-2">
                    <div className="text-muted-foreground">Median pre-switch</div>
                    <div className="text-base font-semibold tabular-nums">{beforeSwitch.toFixed(1)}m</div>
                  </div>
                  <div className="rounded bg-secondary/50 p-2">
                    <div className="text-muted-foreground">Switch rate</div>
                    <div className="text-base font-semibold tabular-nums">{switchRate.toFixed(1)}/hr</div>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">No pattern metrics computed yet.</p>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {planError && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{planError}</span>
        </div>
      )}

      {liveProposal && (
        <Card className="border-primary/40 bg-primary/5">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-primary" />
              Proposed Daily Plan (Afternoon cap {generatedPlan?.afternoon_block_cap_minutes}m · {generatedPlan?.patterns_range})
            </CardTitle>
            {generatedPlan?.cited_memory && generatedPlan.cited_memory.length > 0 && (
              <CardDescription>
                Cited memory:{" "}
                {generatedPlan.cited_memory.map((m) => `[#${m.id}] ${m.note}`).join(" | ")}
              </CardDescription>
            )}
          </CardHeader>
          <CardContent>
            <ProposalCard proposal={liveProposal} />
          </CardContent>
        </Card>
      )}

      {/* Section 1: Planned vs Actual Timeline Overlay + Adherence */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-primary" />
                Plan vs Actual ({activeDay || "..."})
              </CardTitle>
              <CardDescription>
                {adh?.has_plan
                  ? `${adh.total_matched_minutes.toFixed(0)}m matched of ${adh.total_planned_minutes.toFixed(0)}m planned (${adh.overall_completion_pct.toFixed(1)}%)`
                  : "No approved daily focus plan for this day yet. Use 'Plan my day' above and approve it."}
              </CardDescription>
            </div>
            {adh?.has_plan && (
              <Badge variant={adh.overall_completion_pct >= 75 ? "success" : "secondary"}>
                {adh.overall_completion_pct.toFixed(1)}% completion
              </Badge>
            )}
          </div>
        </CardHeader>
        <CardContent className="space-y-5">
          {adherenceQuery.isLoading || sessionsQuery.isLoading ? (
            <Skeleton className="h-32 w-full" />
          ) : adherenceQuery.isError ? (
            <div className="text-sm text-destructive">Failed to load adherence data.</div>
          ) : (
            <>
              {/* Dual Track Overlay: Planned Blocks over Actual Sessions (06:00 - 24:00 view or full 00:00 - 24:00) */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>Planned blocks (top) overlaid above actual tracked sessions (bottom)</span>
                  <span>00:00 — 24:00</span>
                </div>

                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-muted-foreground">Planned</div>
                  <div className="relative h-8 w-full rounded bg-secondary/70 border border-dashed border-border overflow-hidden">
                    {(adh?.blocks ?? []).map((b) => {
                      const sMin = minutesFromMidnight(b.start, activeDay, false);
                      const eMin = minutesFromMidnight(b.end, activeDay, true);
                      const left = (sMin / 1440) * 100;
                      const width = Math.max(((eMin - sMin) / 1440) * 100, 0.5);
                      const meta = getCategoryMeta(b.category);
                      return (
                        <div
                          key={b.index}
                          title={`Planned ${meta.label}: ${formatClock(b.start, activeDay)}-${formatClock(b.end, activeDay, true)} (${b.matched_minutes.toFixed(0)}/${b.planned_minutes.toFixed(0)}m, ${b.completion_pct.toFixed(0)}%)`}
                          style={{ left: `${left}%`, width: `${width}%`, backgroundColor: meta.color }}
                          className="absolute top-0.5 bottom-0.5 rounded-sm opacity-90 border border-white/60 flex items-center justify-center text-[10px] font-medium text-white truncate px-1"
                        >
                          {width > 4 ? `${meta.label}` : ""}
                        </div>
                      );
                    })}
                    {(!adh?.blocks || adh.blocks.length === 0) && (
                      <div className="h-full flex items-center justify-center text-xs text-muted-foreground">
                        No planned blocks on {activeDay}
                      </div>
                    )}
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-muted-foreground">Actual</div>
                  <div className="relative h-8 w-full rounded bg-secondary overflow-hidden">
                    {sessions.map((s) => {
                      const sMin = minutesFromMidnight(s.start, activeDay, false);
                      const eMin = minutesFromMidnight(s.end, activeDay, true);
                      const left = (sMin / 1440) * 100;
                      const width = Math.max(((eMin - sMin) / 1440) * 100, 0.35);
                      const meta = getCategoryMeta(s.category);
                      return (
                        <div
                          key={s.id}
                          title={`${s.app_label} · ${meta.label} (${formatClock(s.start, activeDay)}-${formatClock(s.end, activeDay, true)}, ${formatDuration(s.duration_minutes)})`}
                          style={{ left: `${left}%`, width: `${width}%`, backgroundColor: meta.color }}
                          className="absolute inset-y-0 border-r border-white/25"
                        />
                      );
                    })}
                  </div>
                </div>

                <div className="flex justify-between text-[11px] text-muted-foreground tabular-nums">
                  <span>00:00</span>
                  <span>06:00</span>
                  <span>12:00</span>
                  <span>18:00</span>
                  <span>24:00</span>
                </div>
              </div>

              {adh?.has_plan && (
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 pt-1">
                  <div className="lg:col-span-2 space-y-2">
                    <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                      Block Breakdown
                    </div>
                    {(adh.blocks ?? []).map((b) => {
                      const meta = getCategoryMeta(b.category);
                      const insteadList = b.instead ?? [];
                      return (
                        <div key={b.index} className="rounded-md border border-border p-2.5 space-y-1.5 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span
                                className="w-2.5 h-2.5 rounded-full inline-block"
                                style={{ backgroundColor: meta.color }}
                              />
                              <span className="font-mono">
                                {formatClock(b.start, activeDay)}–{formatClock(b.end, activeDay, true)}
                              </span>
                              <span className="font-medium">{meta.label}</span>
                              {b.label && <span className="text-muted-foreground">({b.label})</span>}
                            </div>
                            <div className="tabular-nums font-medium">
                              {b.matched_minutes.toFixed(0)}m / {b.planned_minutes.toFixed(0)}m ({b.completion_pct.toFixed(0)}%)
                            </div>
                          </div>
                          <Progress value={b.completion_pct} />
                          {insteadList.length > 0 && (
                            <div className="text-[11px] text-muted-foreground">
                              During gaps:{" "}
                              {insteadList
                                .map((g) => `${getCategoryMeta(g.category).label} (${g.minutes.toFixed(0)}m)`)
                                .join(", ")}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                      What Happened Instead
                    </div>
                    <div className="rounded-md border border-border p-3 space-y-2 text-xs">
                      <Progress value={adh.overall_completion_pct} />
                      <div className="text-muted-foreground">
                        Overall completion: <strong className="text-foreground">{adh.overall_completion_pct.toFixed(1)}%</strong>
                      </div>
                      {(adh.gap_categories ?? []).length === 0 ? (
                        <p className="text-muted-foreground">No off-plan gap categories recorded.</p>
                      ) : (
                        <div className="space-y-1.5 pt-1">
                          {(adh.gap_categories ?? []).map((g) => (
                            <div key={g.category} className="flex items-center justify-between">
                              <span className="flex items-center gap-1.5">
                                <span
                                  className="w-2 h-2 rounded-full inline-block"
                                  style={{ backgroundColor: getCategoryMeta(g.category).color }}
                                />
                                {g.category === "untracked" ? "Untracked" : getCategoryMeta(g.category).label}
                              </span>
                              <span className="font-mono tabular-nums">{g.minutes.toFixed(0)}m</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>

      {/* Section 2: Long-Term Memory Notes */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Brain className="w-4 h-4 text-primary" />
                Memory Notes
              </CardTitle>
              <CardDescription>
                Passive observations used to personalize chat advice and daily plans. URLs, file paths, and instructions are rejected in code.
              </CardDescription>
            </div>
            <div className="flex items-center gap-1">
              {(["active", "archived", "all"] as const).map((f) => (
                <Button
                  key={f}
                  size="sm"
                  variant={memFilter === f ? "default" : "outline"}
                  onClick={() => setMemFilter(f)}
                >
                  {f[0].toUpperCase() + f.slice(1)}
                </Button>
              ))}
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Manual Add Form */}
          <form onSubmit={handleAddNote} className="rounded-lg border border-border bg-secondary/30 p-3 space-y-2.5">
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                value={newNote}
                onChange={(e) => setNewNote(e.target.value)}
                placeholder="Add a concise preference, pattern, or goal note (max 240 chars, no URLs/paths/commands)..."
                className="flex-1 min-w-[240px] rounded-md border border-input bg-card px-3 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
              <select
                value={newKind}
                onChange={(e) => setNewKind(e.target.value as "preference" | "pattern" | "goal")}
                className="rounded-md border border-input bg-card px-2.5 py-1.5 text-sm outline-none"
              >
                <option value="preference">preference</option>
                <option value="pattern">pattern</option>
                <option value="goal">goal</option>
              </select>
              <label className="flex items-center gap-1.5 text-xs px-2 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={newPinned}
                  onChange={(e) => setNewPinned(e.target.checked)}
                />
                Pin
              </label>
              <Button type="submit" size="sm" disabled={createMemory.isPending}>
                <Plus className="w-3.5 h-3.5 mr-1" />
                Add note
              </Button>
            </div>
            {memoryActionError && (
              <div className="rounded bg-destructive/10 text-destructive px-2.5 py-1.5 text-xs flex items-center gap-2">
                <AlertCircle className="w-3.5 h-3.5 shrink-0" />
                <span>{memoryActionError}</span>
              </div>
            )}
          </form>

          {memoryQuery.isLoading ? (
            <Skeleton className="h-24 w-full" />
          ) : memoryQuery.isError ? (
            <div className="text-sm text-destructive">Failed to load memory notes.</div>
          ) : (memoryQuery.data?.notes ?? []).length === 0 ? (
            <p className="text-sm text-muted-foreground py-4 text-center">
              No {memFilter === "all" ? "" : memFilter} memory notes yet. Add one above or run reflection.
            </p>
          ) : (
            <div className="space-y-2.5">
              {(memoryQuery.data?.notes ?? []).map((n) => {
                const evLabel = formatEvidenceLabel(n.evidence);
                const isEditing = editingId === n.id;
                return (
                  <div
                    key={n.id}
                    className={`rounded-md border border-border p-3 space-y-2 ${
                      n.status === "archived" ? "bg-muted/40 opacity-80" : "bg-card"
                    }`}
                  >
                    {isEditing ? (
                      <div className="space-y-2">
                        <div className="flex flex-wrap gap-2">
                          <input
                            type="text"
                            value={editNoteText}
                            onChange={(e) => setEditNoteText(e.target.value)}
                            className="flex-1 min-w-[200px] rounded-md border border-input bg-card px-2.5 py-1 text-sm"
                          />
                          <select
                            value={editKind}
                            onChange={(e) => setEditKind(e.target.value as "preference" | "pattern" | "goal")}
                            className="rounded-md border border-input bg-card px-2 py-1 text-xs"
                          >
                            <option value="preference">preference</option>
                            <option value="pattern">pattern</option>
                            <option value="goal">goal</option>
                          </select>
                          <input
                            type="number"
                            step="0.05"
                            min="0"
                            max="1"
                            value={editConfidence}
                            onChange={(e) => setEditConfidence(e.target.value)}
                            className="w-20 rounded-md border border-input bg-card px-2 py-1 text-xs"
                            title="Confidence (0-1)"
                          />
                        </div>
                        <div className="flex gap-1.5">
                          <Button size="sm" onClick={() => void submitEdit(n.id)} disabled={updateMemory.isPending}>
                            <Check className="w-3.5 h-3.5 mr-1" />
                            Save
                          </Button>
                          <Button size="sm" variant="outline" onClick={() => setEditingId(null)}>
                            <X className="w-3.5 h-3.5 mr-1" />
                            Cancel
                          </Button>
                        </div>
                      </div>
                    ) : (
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="space-y-1.5 flex-1 min-w-[240px]">
                          <p className="text-sm text-foreground">{n.note}</p>
                          <div className="flex flex-wrap items-center gap-1.5 text-xs">
                            <Badge variant="outline">{n.kind}</Badge>
                            <Badge variant="secondary">{n.source}</Badge>
                            <Badge variant={n.status === "active" ? "success" : "secondary"}>{n.status}</Badge>
                            {n.pinned && <Badge variant="default">pinned</Badge>}
                            <span className="text-muted-foreground tabular-nums">
                              conf {(n.confidence * 100).toFixed(0)}%
                            </span>
                            {evLabel && (
                              <span className="rounded bg-secondary px-2 py-0.5 font-mono text-[11px] text-secondary-foreground">
                                {evLabel}
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1">
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => beginEdit(n)}
                            title="Edit note"
                          >
                            <Edit3 className="w-3.5 h-3.5" />
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => void pinMemory.mutateAsync({ id: n.id, pinned: !n.pinned })}
                            title={n.pinned ? "Unpin" : "Pin"}
                          >
                            {n.pinned ? <PinOff className="w-3.5 h-3.5" /> : <Pin className="w-3.5 h-3.5" />}
                          </Button>
                          {n.status === "active" ? (
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() => void archiveMemory.mutateAsync(n.id)}
                              title="Archive note"
                            >
                              <Archive className="w-3.5 h-3.5" />
                            </Button>
                          ) : (
                            <Button
                              size="sm"
                              variant="outline"
                              onClick={() =>
                                void updateMemory.mutateAsync({ id: n.id, payload: { status: "active" } })
                              }
                            >
                              Restore
                            </Button>
                          )}
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => void deleteMemory.mutateAsync(n.id)}
                            title="Delete note"
                          >
                            <Trash2 className="w-3.5 h-3.5 text-destructive" />
                          </Button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Section 3: Memory Audit Log with Revert */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <History className="w-4 h-4 text-primary" />
            Memory Change Log
          </CardTitle>
          <CardDescription>
            Every add, edit, pin, archive, delete, and revert event with snapshots. Click Revert to undo a change.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {eventsQuery.isLoading ? (
            <Skeleton className="h-20 w-full" />
          ) : (eventsQuery.data?.events ?? []).length === 0 ? (
            <p className="text-sm text-muted-foreground py-3 text-center">No memory events logged yet.</p>
          ) : (
            <div className="space-y-2 max-h-96 overflow-y-auto pr-1">
              {(eventsQuery.data?.events ?? []).map((ev) => (
                <div
                  key={ev.id}
                  className="rounded-md border border-border px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-3"
                >
                  <div className="space-y-1 flex-1 min-w-[240px]">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge variant={ev.action === "delete" ? "destructive" : "outline"}>{ev.action}</Badge>
                      <span className="font-mono text-muted-foreground">note #{ev.memory_id}</span>
                      <Badge variant="secondary">{ev.actor}</Badge>
                      <span className="text-muted-foreground">{ev.created_at.replace("T", " ")}</span>
                    </div>
                    {ev.reason && <div className="text-foreground">{ev.reason}</div>}
                    <div className="text-[11px] text-muted-foreground break-words">
                      Before: {summarizeSnapshot(ev.before_state)} → After: {summarizeSnapshot(ev.after_state)}
                    </div>
                  </div>
                  {ev.action !== "revert" && (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={revertEvent.isPending}
                      onClick={() => void handleRevert(ev)}
                    >
                      <RotateCcw className="w-3.5 h-3.5 mr-1" />
                      Revert
                    </Button>
                  )}
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
