import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  Clock,
  RotateCcw,
  SkipForward,
  Sparkles,
} from "lucide-react";
import {
  useReviewQueue,
  useReviewStats,
  useSubmitReviewCorrection,
  useUndoReviewCorrection,
} from "@/api/client";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton } from "@/components/ui";
import { formatClock, formatDuration, getCategoryMeta } from "./Today";

const REVIEW_CATEGORIES = [
  { key: "deep_work", shortcut: "1" },
  { key: "debugging", shortcut: "2" },
  { key: "studying", shortcut: "3" },
  { key: "tutorial", shortcut: "4" },
  { key: "communication", shortcut: "5" },
  { key: "entertainment", shortcut: "6" },
  { key: "admin", shortcut: "7" },
  { key: "idle", shortcut: "8" },
] as const;

const REASON_META: Record<string, { label: string; variant: "destructive" | "warning" | "outline" | "success" | "secondary" }> = {
  disagreement: { label: "Disagreement (LLM vs Rules)", variant: "destructive" },
  ambiguous: { label: "Ambiguous source", variant: "warning" },
  audit: { label: "Audit sample", variant: "outline" },
  user: { label: "User labeled", variant: "success" },
  ok: { label: "Auto-matched", variant: "secondary" },
  idle: { label: "Idle", variant: "secondary" },
};

export default function Review() {
  const [browseMode, setBrowseMode] = useState<"queue" | "all">("queue");
  const [selectedDay, setSelectedDay] = useState<string>("");
  const [selectedSessionId, setSelectedSessionId] = useState<number | null>(null);

  const queueQuery = useReviewQueue({ mode: browseMode, day: selectedDay || undefined });
  const statsQuery = useReviewStats();
  const submitMutation = useSubmitReviewCorrection();
  const undoMutation = useUndoReviewCorrection();

  const [skippedIds, setSkippedIds] = useState<number[]>([]);
  const [actionError, setActionError] = useState<string | null>(null);
  const [lastBanner, setLastBanner] = useState<string | null>(null);

  const items = queueQuery.data?.items ?? [];
  const availableDays = queueQuery.data?.available_days ?? [];
  const visibleItems = useMemo(
    () => (browseMode === "queue" ? items.filter((item) => !skippedIds.includes(item.session_id)) : items),
    [browseMode, items, skippedIds],
  );
  const current = useMemo(() => {
    if (visibleItems.length === 0) return null;
    if (selectedSessionId !== null) {
      const picked = visibleItems.find((it) => it.session_id === selectedSessionId);
      if (picked) return picked;
    }
    return visibleItems[0];
  }, [selectedSessionId, visibleItems]);

  const isBusy = submitMutation.isPending || undoMutation.isPending;

  const handleChooseCategory = async (categoryKey: string) => {
    if (!current || isBusy) return;
    setActionError(null);
    try {
      const res = await submitMutation.mutateAsync({
        sessionId: current.session_id,
        correctedCategory: categoryKey,
      });
      setSkippedIds((prev) => prev.filter((id) => id !== current.session_id));
      const label = getCategoryMeta(res.corrected_category).label;
      setLastBanner(
        res.corrected_category === res.original_category
          ? `Confirmed "${label}" for session #${res.session_id}.`
          : `Updated session #${res.session_id} from ${getCategoryMeta(res.original_category).label} to "${label}".`,
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to save label correction.");
    }
  };

  const handleSkip = () => {
    if (!current) return;
    setActionError(null);
    setLastBanner(`Skipped session #${current.session_id} (${current.app_label}).`);
    setSkippedIds((prev) => (prev.includes(current.session_id) ? prev : [...prev, current.session_id]));
  };

  const handleUndo = async () => {
    if (isBusy) return;
    setActionError(null);
    try {
      const res = await undoMutation.mutateAsync();
      setSkippedIds((prev) => prev.filter((id) => id !== res.session_id));
      setLastBanner(
        `Reverted session #${res.session_id} back to "${getCategoryMeta(res.restored_category).label}".`,
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to undo last correction.");
    }
  };

  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;

      const cat = REVIEW_CATEGORIES.find((c) => c.shortcut === ev.key);
      if (cat && current && !isBusy) {
        ev.preventDefault();
        void handleChooseCategory(cat.key);
        return;
      }
      if ((ev.key === "s" || ev.key === "S") && current && !isBusy) {
        ev.preventDefault();
        handleSkip();
        return;
      }
      if ((ev.key === "z" || ev.key === "Z" || ev.key === "u" || ev.key === "U") && !isBusy) {
        if ((statsQuery.data?.corrections_count ?? 0) > 0) {
          ev.preventDefault();
          void handleUndo();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const stats = statsQuery.data;
  const remainingCount = visibleItems.length;
  const reasonCounts = stats?.queue_reason_counts ?? queueQuery.data?.reason_counts ?? {};
  const fmtPct = (val: number | null | undefined) =>
    val !== null && val !== undefined ? `${(val * 100).toFixed(1)}%` : "—";
  const auditAgreementPct = fmtPct(stats?.audit_agreement_rate);
  const flaggedAgreementPct = fmtPct(stats?.flagged_agreement_rate);
  const currentReasonMeta = current
    ? (REASON_META[current.reason] ?? { label: current.reason, variant: "outline" as const })
    : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <ClipboardCheck className="w-5 h-5 text-primary" />
            Review Queue
          </h2>
          <p className="text-sm text-muted-foreground">
            Prioritizes LLM–rules disagreements, ambiguous sources, and a 15% audit sample, or browse all sessions by day.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-border bg-card p-0.5 text-xs">
            <Button
              size="sm"
              variant={browseMode === "queue" ? "default" : "secondary"}
              className="h-7 px-2.5 text-xs"
              onClick={() => {
                setBrowseMode("queue");
                setSelectedSessionId(null);
              }}
            >
              Queue ({stats?.queue_size ?? 0})
            </Button>
            <Button
              size="sm"
              variant={browseMode === "all" ? "default" : "secondary"}
              className="h-7 px-2.5 text-xs"
              onClick={() => {
                setBrowseMode("all");
                setSelectedSessionId(null);
              }}
            >
              All sessions
            </Button>
          </div>

          <select
            aria-label="Filter by day"
            value={selectedDay}
            onChange={(e) => {
              setSelectedDay(e.target.value);
              setSelectedSessionId(null);
            }}
            className="h-8 rounded-md border border-border bg-background px-2.5 text-xs text-foreground"
          >
            <option value="">All days</option>
            {availableDays.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>

          {browseMode === "queue" && skippedIds.length > 0 && (
            <Button size="sm" variant="outline" onClick={() => setSkippedIds([])}>
              Show {skippedIds.length} skipped
            </Button>
          )}
          <Button
            size="sm"
            variant="outline"
            disabled={isBusy || (stats?.corrections_count ?? 0) === 0}
            onClick={() => void handleUndo()}
            title="Shortcut: U or Z"
          >
            <RotateCcw className="w-3.5 h-3.5 mr-1" />
            Undo last
          </Button>
        </div>
      </div>

      {/* Stats Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Audit Sample Agreement</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {statsQuery.isLoading ? <Skeleton className="h-7 w-20" /> : auditAgreementPct}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {stats
              ? `Unbiased accuracy estimate (${stats.audit_kept_count ?? 0}/${stats.audit_sample_count ?? 0} audit sessions confirmed)`
              : "Loading audit stats..."}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Flagged Agreement</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {statsQuery.isLoading ? <Skeleton className="h-7 w-20" /> : flaggedAgreementPct}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {stats
              ? `Disagreement/ambiguous (${stats.flagged_kept_count ?? 0}/${stats.flagged_count ?? 0} confirmed)`
              : "Loading flagged stats..."}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Corrections Made</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {statsQuery.isLoading ? <Skeleton className="h-7 w-16" /> : (stats?.corrections_count ?? 0)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {stats
              ? `${stats.kept_original_count} confirmed · ${stats.changed_category_count} changed (user labels excluded from queue)`
              : "Loading correction history..."}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardDescription>Review Queue Breakdown</CardDescription>
            <CardTitle className="text-2xl tabular-nums">
              {queueQuery.isLoading ? <Skeleton className="h-7 w-16" /> : (stats?.queue_size ?? remainingCount)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {`Disagree ${reasonCounts.disagreement ?? 0} · Ambiguous ${reasonCounts.ambiguous ?? 0} · Audit ${reasonCounts.audit ?? 0}`}
          </CardContent>
        </Card>
      </div>

      {actionError && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-sm text-destructive flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{actionError}</span>
        </div>
      )}

      {lastBanner && !actionError && (
        <div className="rounded-lg border border-border bg-secondary/40 px-4 py-2.5 text-xs text-foreground flex items-center justify-between gap-2">
          <span>{lastBanner}</span>
          <button
            onClick={() => setLastBanner(null)}
            className="text-muted-foreground hover:text-foreground cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Card / Empty / Loading / Error */}
      {queueQuery.isLoading ? (
        <Card>
          <CardContent className="p-6 space-y-4">
            <Skeleton className="h-6 w-48" />
            <Skeleton className="h-16 w-full" />
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {REVIEW_CATEGORIES.map((c) => (
                <Skeleton key={c.key} className="h-10 w-full" />
              ))}
            </div>
          </CardContent>
        </Card>
      ) : queueQuery.isError ? (
        <Card className="border-destructive/40">
          <CardContent className="p-6 text-sm text-destructive flex items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>Failed to load review queue from backend.</span>
            </div>
            <Button size="sm" variant="outline" onClick={() => void queueQuery.refetch()}>
              Retry
            </Button>
          </CardContent>
        </Card>
      ) : !current ? (
        <Card>
          <CardContent className="py-12 text-center space-y-3">
            <CheckCircle2 className="w-10 h-10 text-emerald-600 mx-auto" />
            <h3 className="text-base font-semibold">
              {items.length > 0 && skippedIds.length > 0
                ? "All remaining items in this pass were skipped"
                : "Review queue is clear"}
            </h3>
            <p className="text-sm text-muted-foreground max-w-md mx-auto">
              {items.length > 0 && skippedIds.length > 0
                ? `You skipped ${skippedIds.length} session(s) in this session view.`
                : "No low-confidence sessions currently require review."}
            </p>
            <div className="flex justify-center gap-2 pt-2">
              {skippedIds.length > 0 && (
                <Button size="sm" variant="outline" onClick={() => setSkippedIds([])}>
                  Review skipped ({skippedIds.length})
                </Button>
              )}
              {(stats?.corrections_count ?? 0) > 0 && (
                <Button size="sm" variant="outline" disabled={isBusy} onClick={() => void handleUndo()}>
                  <RotateCcw className="w-3.5 h-3.5 mr-1" />
                  Undo last correction
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      ) : (
        <Card className="max-w-3xl mx-auto">
          <CardHeader className="border-b border-border pb-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle className="text-lg">{current.app_label}</CardTitle>
                  {current.topic_label && (
                    <Badge variant="secondary" className="gap-1">
                      <Sparkles className="w-3 h-3" />
                      {current.topic_label}
                    </Badge>
                  )}
                </div>
                <CardDescription className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1">
                    <Clock className="w-3.5 h-3.5" />
                    {current.day} · {formatClock(current.start, current.day)}–{formatClock(current.end, current.day, true)}
                  </span>
                  <span>·</span>
                  <span className="font-medium text-foreground">{formatDuration(current.duration_minutes)}</span>
                </CardDescription>
              </div>

              <div className="flex items-center gap-2">
                {currentReasonMeta && (
                  <Badge variant={currentReasonMeta.variant} className="text-xs">
                    {currentReasonMeta.label}
                  </Badge>
                )}
                <Badge variant="outline" className="font-mono text-xs">
                  Session #{current.session_id}
                </Badge>
              </div>
            </div>
          </CardHeader>

          <CardContent className="p-5 space-y-5">
            {/* Neighbor Context */}
            <div className="rounded-md bg-secondary/45 px-3.5 py-2.5 text-xs flex flex-wrap items-center gap-2 text-muted-foreground">
              <span className="font-medium text-foreground">Context:</span>
              <span>{current.prev_app_label ?? "(start of day)"}</span>
              <ArrowRight className="w-3.5 h-3.5" />
              <span className="font-semibold text-foreground">{current.app_label}</span>
              <ArrowRight className="w-3.5 h-3.5" />
              <span>{current.next_app_label ?? "(end of day)"}</span>
            </div>

            {/* Classifier Guess */}
            <div className="rounded-md border border-border p-3.5 space-y-1.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-muted-foreground">Classifier guess:</span>
                  <Badge
                    variant="outline"
                    style={{
                      borderColor: getCategoryMeta(current.category).color,
                      color: getCategoryMeta(current.category).color,
                    }}
                  >
                    {getCategoryMeta(current.category).label}
                  </Badge>
                  <Badge variant="secondary">{current.category_source}</Badge>
                </div>
                <span className="font-mono font-medium tabular-nums">
                  Confidence {(current.confidence * 100).toFixed(0)}%
                </span>
              </div>
              {current.classification_reason && (
                <p className="text-muted-foreground">Reason: {current.classification_reason}</p>
              )}
            </div>

            {/* Category Selection Grid */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs text-muted-foreground">
                <span>Choose the correct category (press keys 1–8, S to skip, U to undo):</span>
                <span>{remainingCount} left</span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {REVIEW_CATEGORIES.map((c) => {
                  const meta = getCategoryMeta(c.key);
                  const isCurrentGuess = current.category === c.key;
                  return (
                    <Button
                      key={c.key}
                      variant={isCurrentGuess ? "secondary" : "outline"}
                      disabled={isBusy}
                      onClick={() => void handleChooseCategory(c.key)}
                      className="justify-between h-auto py-2.5 px-3"
                    >
                      <span className="flex items-center gap-2 truncate">
                        <span
                          className="w-2.5 h-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: meta.color }}
                        />
                        <span className="truncate">{meta.label}</span>
                      </span>
                      <kbd className="text-[10px] font-mono rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
                        {c.shortcut}
                      </kbd>
                    </Button>
                  );
                })}
              </div>
            </div>

            <div className="flex items-center justify-between pt-1 border-t border-border">
              {browseMode === "queue" ? (
                <Button size="sm" variant="outline" disabled={isBusy} onClick={handleSkip}>
                  <SkipForward className="w-3.5 h-3.5 mr-1" />
                  Skip (S)
                </Button>
              ) : (
                <span className="text-xs text-muted-foreground">
                  All-sessions mode ({visibleItems.length} session{visibleItems.length === 1 ? "" : "s"})
                </span>
              )}
              <Button
                size="sm"
                variant="outline"
                disabled={isBusy || (stats?.corrections_count ?? 0) === 0}
                onClick={() => void handleUndo()}
              >
                <RotateCcw className="w-3.5 h-3.5 mr-1" />
                Undo last (U)
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {browseMode === "all" && visibleItems.length > 0 && (
        <Card className="max-w-3xl mx-auto">
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">
              Browse Sessions ({visibleItems.length}{selectedDay ? ` on ${selectedDay}` : ""})
            </CardTitle>
            <CardDescription className="text-xs">
              Click any session to inspect or re-label it above (user-corrected labels keep category_source="user").
            </CardDescription>
          </CardHeader>
          <CardContent className="max-h-72 overflow-y-auto divide-y divide-border p-0">
            {visibleItems.map((it) => {
              const isSelected = current?.session_id === it.session_id;
              const rMeta = REASON_META[it.reason] ?? { label: it.reason, variant: "outline" as const };
              return (
                <button
                  key={it.session_id}
                  type="button"
                  onClick={() => setSelectedSessionId(it.session_id)}
                  className={`w-full text-left px-4 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 transition-colors cursor-pointer ${
                    isSelected ? "bg-secondary" : "hover:bg-secondary/40"
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono text-muted-foreground">#{it.session_id}</span>
                    <span className="font-medium truncate">{it.app_label}</span>
                    {it.topic_label && (
                      <span className="text-muted-foreground truncate">· {it.topic_label}</span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-muted-foreground tabular-nums">
                      {it.day} {formatClock(it.start, it.day)} ({formatDuration(it.duration_minutes)})
                    </span>
                    <Badge variant={rMeta.variant} className="text-[10px]">
                      {it.reason}
                    </Badge>
                    <Badge variant="outline" className="text-[10px]">
                      {getCategoryMeta(it.category).label}
                    </Badge>
                  </div>
                </button>
              );
            })}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
