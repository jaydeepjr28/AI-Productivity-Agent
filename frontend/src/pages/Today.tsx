import { useEffect, useState } from "react";
import { AlertCircle, Calendar, ChevronLeft, ChevronRight, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  shiftDate,
  useAvailableDateRange,
  useGoalsProgress,
  useSessions,
  useUsage,
  type SessionPublic,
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

export const CATEGORY_META: Record<string, { label: string; color: string }> = {
  deep_work: { label: "Deep Work", color: "#2563eb" },
  debugging: { label: "Debugging", color: "#7c3aed" },
  studying: { label: "Studying", color: "#0d9488" },
  tutorial: { label: "Tutorials", color: "#d97706" },
  communication: { label: "Communication", color: "#0284c7" },
  entertainment: { label: "Entertainment", color: "#e11d48" },
  admin: { label: "Admin", color: "#64748b" },
  idle: { label: "Idle", color: "#94a3b8" },
};

export function getCategoryMeta(category: string) {
  return CATEGORY_META[category] ?? { label: category, color: "#64748b" };
}

export function formatDuration(minutes: number): string {
  const total = Math.round(minutes);
  if (total <= 0) return "0m";
  const h = Math.floor(total / 60);
  const m = total % 60;
  if (h === 0) return `${m}m`;
  return `${h}h ${m}m`;
}

export function minutesFromMidnight(iso: string, sessionDay: string, isEnd = false): number {
  if (isEnd && iso.slice(0, 10) > sessionDay) {
    return 1440;
  }
  const [hh, mm, ss] = iso.slice(11, 19).split(":").map(Number);
  return hh * 60 + mm + (ss || 0) / 60;
}

export function formatClock(iso: string, sessionDay: string, isEnd = false): string {
  if (isEnd && iso.slice(0, 10) > sessionDay) {
    return "24:00";
  }
  return iso.slice(11, 16);
}

function formatDateHeading(day: string): string {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d).toLocaleDateString("en-US", {
    weekday: "short",
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function SessionTimeline({ sessions }: { sessions: SessionPublic[] }) {
  const [hovered, setHovered] = useState<SessionPublic | null>(null);
  const activeSessions = sessions.filter((s) => s.category !== "idle");
  const hourTicks = [0, 4, 8, 12, 16, 20, 24];
  const presentCategories = Array.from(new Set(activeSessions.map((s) => s.category)));

  return (
    <div className="space-y-3">
      <div className="relative pt-2">
        <div className="relative h-12 w-full rounded-md bg-secondary/70 border border-border overflow-hidden">
          {hourTicks.slice(1, -1).map((h) => (
            <div
              key={h}
              className="absolute top-0 bottom-0 border-l border-border/70 pointer-events-none"
              style={{ left: `${(h / 24) * 100}%` }}
            />
          ))}
          {activeSessions.map((s) => {
            const startMin = minutesFromMidnight(s.start, s.day, false);
            const endMin = minutesFromMidnight(s.end, s.day, true);
            const leftPct = (startMin / 1440) * 100;
            const widthPct = Math.max(((endMin - startMin) / 1440) * 100, 0.35);
            const meta = getCategoryMeta(s.category);
            const isSelected = hovered?.id === s.id;
            return (
              <button
                key={s.id}
                type="button"
                aria-label={`${s.app_label} (${meta.label})`}
                onMouseEnter={() => setHovered(s)}
                onFocus={() => setHovered(s)}
                onMouseLeave={() => setHovered((cur) => (cur?.id === s.id ? null : cur))}
                className="absolute top-1.5 bottom-1.5 rounded-xs transition-opacity focus:outline-none focus:ring-2 focus:ring-ring cursor-pointer overflow-hidden flex items-center px-1"
                style={{
                  left: `${leftPct}%`,
                  width: `${widthPct}%`,
                  backgroundColor: meta.color,
                  opacity: hovered && !isSelected ? 0.65 : 1,
                }}
              >
                {widthPct >= 3.5 && (
                  <span className="truncate text-[10px] font-medium text-white">
                    {s.app_label}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="relative h-5 mt-1 text-[11px] text-muted-foreground">
          {hourTicks.map((h) => (
            <span
              key={h}
              className="absolute -translate-x-1/2 first:translate-x-0 last:-translate-x-full"
              style={{ left: `${(h / 24) * 100}%` }}
            >
              {String(h).padStart(2, "0")}:00
            </span>
          ))}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 min-h-8 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          {presentCategories.map((cat) => {
            const meta = getCategoryMeta(cat);
            return (
              <span key={cat} className="inline-flex items-center gap-1.5 text-muted-foreground">
                <span className="h-2.5 w-2.5 rounded-xs" style={{ backgroundColor: meta.color }} />
                {meta.label}
              </span>
            );
          })}
          <span className="inline-flex items-center gap-1.5 text-muted-foreground">
            <span className="h-2.5 w-2.5 rounded-xs bg-secondary border border-border" />
            Idle / gap
          </span>
        </div>

        {hovered ? (
          <div className="inline-flex items-center gap-2 rounded-md border border-border bg-secondary/60 px-2.5 py-1 text-foreground">
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: getCategoryMeta(hovered.category).color }}
            />
            <span className="font-medium">{hovered.app_label}</span>
            <span className="text-muted-foreground">{getCategoryMeta(hovered.category).label}</span>
            <span className="font-medium">{formatDuration(hovered.duration_minutes)}</span>
            <span className="text-muted-foreground">
              {formatClock(hovered.start, hovered.day, false)}–{formatClock(hovered.end, hovered.day, true)}
            </span>
          </div>
        ) : (
          <span className="text-muted-foreground">Hover a block to inspect app/tab, category, and time range</span>
        )}
      </div>
    </div>
  );
}

export default function Today() {
  const rangeQuery = useAvailableDateRange();
  const [selectedDay, setSelectedDay] = useState<string>("");
  const [breakdownMode, setBreakdownMode] = useState<"category" | "tab">("category");

  useEffect(() => {
    if (rangeQuery.data && !selectedDay) {
      setSelectedDay(rangeQuery.data.maxDay);
    }
  }, [rangeQuery.data, selectedDay]);

  const activeDay = selectedDay || rangeQuery.data?.maxDay || "";
  const weekStart = activeDay ? shiftDate(activeDay, -6) : "";

  const categoryUsage = useUsage(activeDay, activeDay, "category", Boolean(activeDay));
  const tabUsage = useUsage(activeDay, activeDay, "tab", Boolean(activeDay));
  const weeklyUsage = useUsage(weekStart, activeDay, "day", Boolean(activeDay));
  const sessionsQuery = useSessions(activeDay, Boolean(activeDay));
  const goalsQuery = useGoalsProgress(activeDay, Boolean(activeDay));

  const isLoading =
    rangeQuery.isLoading ||
    !activeDay ||
    categoryUsage.isLoading ||
    tabUsage.isLoading ||
    weeklyUsage.isLoading ||
    sessionsQuery.isLoading ||
    goalsQuery.isLoading;

  const firstError =
    rangeQuery.error ||
    categoryUsage.error ||
    tabUsage.error ||
    weeklyUsage.error ||
    sessionsQuery.error ||
    goalsQuery.error;

  function handleRetry() {
    void rangeQuery.refetch();
    void categoryUsage.refetch();
    void tabUsage.refetch();
    void weeklyUsage.refetch();
    void sessionsQuery.refetch();
    void goalsQuery.refetch();
  }

  const minDay = rangeQuery.data?.minDay ?? activeDay;
  const maxDay = rangeQuery.data?.maxDay ?? activeDay;
  const canStepBack = Boolean(activeDay && minDay && activeDay > minDay);
  const canStepForward = Boolean(activeDay && maxDay && activeDay < maxDay);

  if (firstError) {
    return (
      <Card className="border-rose-200 bg-rose-50/40">
        <CardContent className="p-6 flex items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertCircle className="h-5 w-5 text-rose-600 mt-0.5 shrink-0" />
            <div>
              <p className="text-sm font-medium text-rose-900">Unable to load activity data</p>
              <p className="text-xs text-rose-700 mt-1">
                {firstError instanceof Error ? firstError.message : "Backend request failed."}
              </p>
            </div>
          </div>
          <Button variant="outline" size="sm" onClick={handleRetry}>
            <RefreshCw className="h-3.5 w-3.5" />
            Retry
          </Button>
        </CardContent>
      </Card>
    );
  }

  if (isLoading) {
    return (
      <div className="space-y-6">
        <div className="flex items-center justify-between">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-9 w-64" />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
          <Skeleton className="h-28" />
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Skeleton className="h-72" />
          <Skeleton className="h-72" />
        </div>
        <Skeleton className="h-44" />
      </div>
    );
  }

  const usage = categoryUsage.data!;
  const sessions = sessionsQuery.data!.sessions;
  const goals = goalsQuery.data!.goals;
  const trendItems = (weeklyUsage.data?.items ?? []).map((item) => ({
    day: item.key,
    shortDay: item.key.slice(5),
    minutes: Math.round(item.minutes),
    sessionCount: item.session_count,
  }));

  const categoryChartData = usage.items
    .filter((item) => item.key !== "idle")
    .map((item) => {
      const meta = getCategoryMeta(item.key);
      return {
        key: item.key,
        label: meta.label,
        color: meta.color,
        minutes: Math.round(item.minutes),
        sessionCount: item.session_count,
      };
    });

  const tabChartData = (tabUsage.data?.items ?? []).map((item) => {
    const meta = getCategoryMeta(item.category ?? "admin");
    return {
      key: item.key,
      label: item.key,
      color: meta.color,
      categoryLabel: meta.label,
      minutes: Math.round(item.minutes),
      sessionCount: item.session_count,
    };
  });

  const breakdownData = breakdownMode === "category" ? categoryChartData : tabChartData;
  const breakdownHeight = Math.max(240, breakdownData.length * 30);

  const activePct =
    usage.total_minutes > 0 ? Math.round((usage.active_minutes / usage.total_minutes) * 100) : 0;
  const hasDayData = usage.total_minutes > 0 || sessions.length > 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight">{formatDateHeading(activeDay)}</h2>
          <p className="text-xs text-muted-foreground mt-0.5">
            {rangeQuery.data?.hasAnyData ? `Tracked range: ${minDay} to ${maxDay}` : "No tracked activity yet"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="icon"
            aria-label="Previous day"
            disabled={!canStepBack}
            onClick={() => setSelectedDay(shiftDate(activeDay, -1))}
          >
            <ChevronLeft className="h-4 w-4" />
          </Button>

          <label className="relative flex items-center">
            <Calendar className="h-3.5 w-3.5 text-muted-foreground absolute left-2.5 pointer-events-none" />
            <input
              type="date"
              aria-label="Select date"
              value={activeDay}
              min={minDay}
              max={maxDay}
              onChange={(e) => {
                if (e.target.value) setSelectedDay(e.target.value);
              }}
              className="h-8 rounded-md border border-border bg-card pl-8 pr-2.5 text-sm font-medium focus:outline-none focus:ring-2 focus:ring-ring"
            />
          </label>

          <Button
            variant="outline"
            size="icon"
            aria-label="Next day"
            disabled={!canStepForward}
            onClick={() => setSelectedDay(shiftDate(activeDay, 1))}
          >
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
      </div>

      {!hasDayData ? (
        <Card>
          <CardContent className="p-10 text-center space-y-2">
            <p className="text-sm font-medium">
              {rangeQuery.data?.hasAnyData
                ? `No activity recorded for ${activeDay}`
                : "No activity tracked in this database yet"}
            </p>
            <p className="text-xs text-muted-foreground">
              {rangeQuery.data?.hasAnyData
                ? `Select another day within ${minDay} to ${maxDay} to inspect sessions and metrics.`
                : "Start the Windows tracker with `uv run python -m backend.tracker` to record live activity."}
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Total Tracked</CardDescription>
                <CardTitle className="text-2xl font-bold">{formatDuration(usage.total_minutes)}</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-xs text-muted-foreground">
                  {Math.round(usage.total_minutes)} min across {sessions.length} sessions
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Active Time</CardDescription>
                <CardTitle className="text-2xl font-bold text-blue-600">
                  {formatDuration(usage.active_minutes)}
                </CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-xs text-muted-foreground">
                  {Math.round(usage.active_minutes)} min ({activePct}% of tracked time)
                </p>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardDescription>Idle Time</CardDescription>
                <CardTitle className="text-2xl font-bold text-slate-500">
                  {formatDuration(usage.idle_minutes)}
                </CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-xs text-muted-foreground">
                  {Math.round(usage.idle_minutes)} min away or locked
                </p>
              </CardContent>
            </Card>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card>
              <CardHeader>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <CardTitle>
                      {breakdownMode === "category" ? "Category Breakdown" : "Apps & Tabs Breakdown"}
                    </CardTitle>
                    <CardDescription>
                      {breakdownMode === "category"
                        ? "Active time by category (idle shown separately above)"
                        : "Active time by app and browser site (colored by category)"}
                    </CardDescription>
                  </div>
                  <div className="inline-flex rounded-md border border-border bg-secondary p-0.5 text-xs">
                    <button
                      type="button"
                      onClick={() => setBreakdownMode("category")}
                      className={`px-2.5 py-1 rounded-xs font-medium transition-colors cursor-pointer ${
                        breakdownMode === "category"
                          ? "bg-card text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Category
                    </button>
                    <button
                      type="button"
                      onClick={() => setBreakdownMode("tab")}
                      className={`px-2.5 py-1 rounded-xs font-medium transition-colors cursor-pointer ${
                        breakdownMode === "tab"
                          ? "bg-card text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Apps & Tabs
                    </button>
                  </div>
                </div>
              </CardHeader>
              <CardContent>
                <div className="w-full" style={{ height: breakdownHeight }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={breakdownData}
                      layout="vertical"
                      margin={{ top: 4, right: 24, left: 8, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                      <XAxis
                        type="number"
                        tick={{ fontSize: 11, fill: "#64748b" }}
                        tickFormatter={(v) => formatDuration(Number(v))}
                      />
                      <YAxis
                        type="category"
                        dataKey="label"
                        width={breakdownMode === "tab" ? 165 : 108}
                        tick={{ fontSize: 11, fill: "#334155" }}
                      />
                      <Tooltip
                        formatter={(value, _name, item) => [
                          `${formatDuration(Number(value))} (${item.payload.sessionCount} sessions)`,
                          item.payload.categoryLabel ?? item.payload.label,
                        ]}
                      />
                      <Bar dataKey="minutes" radius={[0, 4, 4, 0]}>
                        {breakdownData.map((entry) => (
                          <Cell key={entry.key} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Last 7 Days Trend</CardTitle>
                <CardDescription>
                  Daily active time from {weekStart} to {activeDay}
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={trendItems} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                      <XAxis dataKey="shortDay" tick={{ fontSize: 11, fill: "#64748b" }} />
                      <YAxis
                        tick={{ fontSize: 11, fill: "#64748b" }}
                        tickFormatter={(v) => formatDuration(Number(v))}
                      />
                      <Tooltip
                        labelFormatter={(_label, payload) => payload?.[0]?.payload?.day ?? ""}
                        formatter={(value, _name, item) => [
                          `${formatDuration(Number(value))} (${item.payload.sessionCount} sessions)`,
                          "Active",
                        ]}
                      />
                      <Bar dataKey="minutes" radius={[4, 4, 0, 0]}>
                        {trendItems.map((entry) => (
                          <Cell
                            key={entry.day}
                            fill={entry.day === activeDay ? "#2563eb" : "#93c5fd"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Session Timeline</CardTitle>
              <CardDescription>
                Active blocks across 24 hours (idle periods appear as gaps; raw titles remain local)
              </CardDescription>
            </CardHeader>
            <CardContent>
              <SessionTimeline sessions={sessions} />
            </CardContent>
          </Card>

          <div className="space-y-3">
            <h3 className="text-sm font-semibold">Goal Progress</h3>
            {goals.length === 0 ? (
              <p className="text-xs text-muted-foreground">No goals configured in this database yet.</p>
            ) : (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {goals.map((goal) => {
                const primaryColor = getCategoryMeta(goal.categories[0] ?? "deep_work").color;
                return (
                  <Card key={goal.id}>
                    <CardHeader className="pb-2">
                      <div className="flex items-start justify-between gap-2">
                        <CardTitle className="text-sm">{goal.name}</CardTitle>
                        <Badge variant={goal.met ? "success" : "warning"}>
                          {goal.met ? "Met" : "Not met"}
                        </Badge>
                      </div>
                      <CardDescription>{goal.description}</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-2.5">
                      <div className="flex items-baseline justify-between text-xs">
                        <span className="font-semibold text-foreground">
                          {formatDuration(goal.actual_minutes)}
                        </span>
                        <span className="text-muted-foreground">
                          Target {goal.operator} {formatDuration(goal.target_minutes)} ({goal.progress_pct}%)
                        </span>
                      </div>
                      <Progress
                        value={goal.progress_pct}
                        indicatorColor={
                          goal.met ? (goal.operator === "<=" ? "#10b981" : primaryColor) : "#d97706"
                        }
                      />
                      <div className="flex flex-wrap gap-1.5 pt-0.5">
                        {goal.categories.map((cat) => {
                          const meta = getCategoryMeta(cat);
                          return (
                            <span
                              key={cat}
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] bg-secondary text-secondary-foreground"
                            >
                              <span
                                className="h-1.5 w-1.5 rounded-full"
                                style={{ backgroundColor: meta.color }}
                              />
                              {meta.label}
                            </span>
                          );
                        })}
                      </div>
                    </CardContent>
                  </Card>
                );
              })}
            </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
