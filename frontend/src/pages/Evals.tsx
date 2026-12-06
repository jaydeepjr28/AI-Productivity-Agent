import {
  AlertCircle,
  AlertTriangle,
  Bot,
  Brain,
  CheckCircle2,
  FlaskConical,
  RefreshCw,
  Terminal,
  UserCheck,
  XCircle,
} from "lucide-react";
import {
  type ClassifierEvalEndpointResponse,
  useAgentEval,
  useClassifierEval,
  useReflectionEval,
} from "@/api/client";
import { Badge, Button, Card, CardContent, CardDescription, CardHeader, CardTitle, Skeleton } from "@/components/ui";
import { getCategoryMeta } from "./Today";

type ClassifierEvalRunItem = NonNullable<ClassifierEvalEndpointResponse["runs"]>[number];

interface ClassifierSplitMetrics {
  total: number;
  correct: number;
  accuracy: number;
  ambiguous_total?: number;
  ambiguous_correct?: number;
  ambiguous_accuracy?: number;
  same_domain_total?: number;
  same_domain_correct?: number;
  same_domain_accuracy?: number;
  fallback_count?: number;
  grouped_correct?: number;
  grouped_accuracy?: number;
  per_category?: Record<string, { total: number; correct: number; accuracy: number }>;
  confusions?: Record<string, number>;
  errors?: Array<{ id: string; app_label: string; expected: string; predicted: string }>;
}

interface ClassifierSplitBlock {
  rules?: ClassifierSplitMetrics | null;
  llm?: ClassifierSplitMetrics | null;
  accuracy_delta?: number | null;
}

function pct(val: number | undefined | null): string {
  if (val === undefined || val === null) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function RunMetadataBadges({
  mode,
  model,
  timestamp,
}: {
  mode?: string | null;
  model?: string | null;
  timestamp?: string | null;
}) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs">
      {mode && (
        <Badge variant={mode === "live" ? "success" : "warning"}>
          {mode}
        </Badge>
      )}
      {model && (
        <Badge variant="outline" className="font-mono">
          {model}
        </Badge>
      )}
      {timestamp && (
        <Badge variant="secondary" className="font-mono">
          {timestamp.replace("T", " ")}
        </Badge>
      )}
    </div>
  );
}

function EmptyEvalBox({ title, command, note }: { title: string; command: string; note?: string }) {
  return (
    <div className="rounded-md border border-dashed border-border bg-secondary/25 p-5 space-y-2.5 text-xs">
      <div className="font-medium text-foreground flex items-center gap-2">
        <Terminal className="w-4 h-4 text-primary" />
        <span>{title}</span>
      </div>
      {note && <p className="text-muted-foreground">{note}</p>}
      <pre className="rounded bg-card border border-border px-3 py-2 font-mono text-[11px] overflow-x-auto select-all">
        {command}
      </pre>
    </div>
  );
}

function SplitSummaryGrid({ title, block }: { title: string; block: ClassifierSplitBlock }) {
  const rules = block.rules;
  const llm = block.llm;
  if (!rules) return null;

  return (
    <div className="rounded-md border border-border p-3.5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          {title} ({rules.total} examples)
        </span>
        {block.accuracy_delta !== undefined && block.accuracy_delta !== null && (
          <Badge variant={block.accuracy_delta >= 0 ? "success" : "destructive"}>
            Delta {block.accuracy_delta >= 0 ? "+" : ""}
            {(block.accuracy_delta * 100).toFixed(1)}%
          </Badge>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div className="rounded bg-secondary/50 p-2.5 space-y-1">
          <div className="font-medium text-muted-foreground">Rules Baseline</div>
          <div className="text-lg font-semibold tabular-nums">
            {pct(rules.accuracy)} ({rules.correct}/{rules.total})
          </div>
          <div className="text-muted-foreground">
            Ambiguous: {pct(rules.ambiguous_accuracy)} ({rules.ambiguous_correct ?? 0}/{rules.ambiguous_total ?? 0})
          </div>
          <div className="text-muted-foreground">
            Same-domain: {pct(rules.same_domain_accuracy)} ({rules.same_domain_correct ?? 0}/{rules.same_domain_total ?? 0})
          </div>
        </div>

        <div className="rounded bg-secondary/50 p-2.5 space-y-1">
          <div className="font-medium text-muted-foreground">LLM Classifier</div>
          {llm ? (
            <>
              <div className="text-lg font-semibold tabular-nums">
                {pct(llm.accuracy)} ({llm.correct}/{llm.total})
              </div>
              <div className="text-muted-foreground">
                Ambiguous: {pct(llm.ambiguous_accuracy)} ({llm.ambiguous_correct ?? 0}/{llm.ambiguous_total ?? 0})
              </div>
              <div className="text-muted-foreground">
                Same-domain: {pct(llm.same_domain_accuracy)} ({llm.same_domain_correct ?? 0}/{llm.same_domain_total ?? 0})
              </div>
            </>
          ) : (
            <div className="text-muted-foreground py-3">LLM results unavailable for this split.</div>
          )}
        </div>
      </div>
    </div>
  );
}

function RunComparisonCard({ run, isLatest }: { run: ClassifierEvalRunItem; isLatest: boolean }) {
  const dev = (run.dev ?? null) as ClassifierSplitBlock | null;
  const held = (run.held_out ?? null) as ClassifierSplitBlock | null;
  const splits = [
    { label: "Dev", block: dev },
    { label: "Held-Out", block: held },
  ].filter((item): item is { label: string; block: ClassifierSplitBlock } => Boolean(item.block));

  return (
    <div className="rounded-md border border-border bg-card p-3.5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <RunMetadataBadges mode={run.mode} model={run.model} timestamp={run.timestamp} />
        <div className="flex items-center gap-1.5">
          {isLatest && <Badge variant="default">latest</Badge>}
          <code className="font-mono text-[11px] text-muted-foreground">{run.filename}</code>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
        {splits.map(({ label, block }) => (
          <div key={label} className="rounded bg-secondary/45 p-2.5 space-y-1">
            <div className="flex items-center justify-between gap-1">
              <span className="font-semibold text-muted-foreground uppercase tracking-wide">{label}</span>
              {block.accuracy_delta !== undefined && block.accuracy_delta !== null && (
                <Badge variant={block.accuracy_delta >= 0 ? "success" : "destructive"}>
                  {block.accuracy_delta >= 0 ? "+" : ""}
                  {(block.accuracy_delta * 100).toFixed(1)}%
                </Badge>
              )}
            </div>
            <div className="font-semibold tabular-nums">
              LLM {pct(block.llm?.accuracy)}
              {block.llm ? ` (${block.llm.correct}/${block.llm.total})` : ""}
            </div>
            <div className="text-muted-foreground tabular-nums">
              Rules {pct(block.rules?.accuracy)}
              {block.rules ? ` (${block.rules.correct}/${block.rules.total})` : ""}
            </div>
            <div className="text-muted-foreground tabular-nums">
              Same-domain {pct(block.llm?.same_domain_accuracy)} | Fallbacks {block.llm?.fallback_count ?? 0}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function Evals() {
  const clfQuery = useClassifierEval();
  const agentQuery = useAgentEval();
  const reflectQuery = useReflectionEval();

  const clf = clfQuery.data;
  const devBlock = (clf?.dev ?? null) as ClassifierSplitBlock | null;
  const heldBlock = (clf?.held_out ?? null) as ClassifierSplitBlock | null;
  const sessionsEval = (clf?.sessions_eval ?? null) as
    | {
        mode?: string;
        model?: string;
        timestamp?: string;
        dataset_note?: string;
        sample_size?: number;
        unmatched_count?: number;
        accuracy_delta?: number | null;
        grouped_accuracy_delta?: number | null;
        rules?: ClassifierSplitMetrics;
        llm?: ClassifierSplitMetrics;
      }
    | null;
  const userEval = (clf?.user_eval ?? null) as
    | {
        mode?: string;
        model?: string;
        timestamp?: string;
        count?: number;
        rules?: ClassifierSplitMetrics;
        llm?: ClassifierSplitMetrics | null;
      }
    | null;

  const heldCats = Object.entries(heldBlock?.rules?.per_category ?? {});
  const heldLlmCats = heldBlock?.llm?.per_category ?? {};
  const rulesConfusions = Object.entries(heldBlock?.rules?.confusions ?? {}).slice(0, 5);
  const llmConfusions = Object.entries(heldBlock?.llm?.confusions ?? {}).slice(0, 5);
  const heldErrors = (heldBlock?.llm?.errors ?? heldBlock?.rules?.errors ?? []);

  const agentData = agentQuery.data;
  const reflectData = reflectQuery.data;

  const refreshAll = () => {
    void clfQuery.refetch();
    void agentQuery.refetch();
    void reflectQuery.refetch();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <FlaskConical className="w-5 h-5 text-primary" />
            Evaluation Results
          </h2>
          <p className="text-sm text-muted-foreground">
            Read-only stored evaluation artifacts under <code className="font-mono text-xs">data/eval_results/</code>. Re-run checks cleanly via CLI commands shown below.
          </p>
        </div>

        <Button size="sm" variant="outline" onClick={refreshAll}>
          <RefreshCw className="w-3.5 h-3.5 mr-1.5" />
          Reload stored reports
        </Button>
      </div>

      {/* Section 1: Classifier Eval */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <FlaskConical className="w-4 h-4 text-primary" />
                Synthetic Classifier Eval
              </CardTitle>
              <CardDescription>
                Rules baseline versus LLM accuracy across dev and held-out splits, plus ambiguous domain subsets.
              </CardDescription>
            </div>
            {clf?.available && (
              <RunMetadataBadges mode={clf.mode} model={clf.model} timestamp={clf.timestamp} />
            )}
          </div>
        </CardHeader>
        <CardContent className="space-y-5">
          {clfQuery.isLoading ? (
            <Skeleton className="h-40 w-full" />
          ) : clfQuery.isError ? (
            <div className="text-sm text-destructive flex items-center gap-2">
              <AlertCircle className="w-4 h-4" />
              <span>Could not load classifier evaluation endpoint.</span>
            </div>
          ) : !clf?.available ? (
            <EmptyEvalBox
              title="No stored classifier eval result yet"
              note="Run the CLI below to evaluate rules vs LLM and write data/eval_results/classifier.json:"
              command={clf?.rerun_command ?? "uv run python -m backend.classify --eval"}
            />
          ) : (
            <>
              {clf.split && (clf.split.held_out ?? 0) < 50 && (
                <div className="rounded-md border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900 flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 text-amber-700" />
                  <span>
                    Small-sample warning: held-out set has <strong>{clf.split.held_out}</strong> examples (total {clf.split.total}, dev {clf.split.dev}). Percentages shift noticeably per single example.
                  </span>
                </div>
              )}

              {(clf.same_domain_ambiguous_domains ?? []).length > 0 && (
                <div className="flex flex-wrap items-center gap-1.5 text-xs">
                  <span className="text-muted-foreground">Same-domain ambiguous domains:</span>
                  {(clf.same_domain_ambiguous_domains ?? []).map((dom) => (
                    <Badge key={dom} variant="outline" className="font-mono">
                      {dom}
                    </Badge>
                  ))}
                </div>
              )}

              {(clf.runs ?? []).length >= 2 && (
                <div className="space-y-2">
                  <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                    Model Comparison ({(clf.runs ?? []).length} stored runs)
                  </div>
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {(clf.runs ?? []).map((run, idx) => (
                      <RunComparisonCard key={run.filename} run={run} isLatest={idx === 0} />
                    ))}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {devBlock && <SplitSummaryGrid title="Dev Split" block={devBlock} />}
                {heldBlock && <SplitSummaryGrid title="Held-Out Split" block={heldBlock} />}
              </div>

              {/* Held-out per-category breakdown */}
              {heldCats.length > 0 && (
                <div className="space-y-2">
                  <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                    Held-Out Per-Category Accuracy
                  </div>
                  <div className="overflow-x-auto rounded-md border border-border">
                    <table className="w-full text-xs">
                      <thead className="bg-secondary/50 text-left text-muted-foreground">
                        <tr>
                          <th className="px-3 py-2 font-medium">Category</th>
                          <th className="px-3 py-2 font-medium">Examples</th>
                          <th className="px-3 py-2 font-medium">Rules</th>
                          <th className="px-3 py-2 font-medium">LLM</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border">
                        {heldCats.map(([cat, rStats]) => {
                          const lStats = heldLlmCats[cat];
                          const meta = getCategoryMeta(cat);
                          return (
                            <tr key={cat}>
                              <td className="px-3 py-2 font-medium flex items-center gap-2">
                                <span
                                  className="w-2.5 h-2.5 rounded-full inline-block"
                                  style={{ backgroundColor: meta.color }}
                                />
                                {meta.label}
                              </td>
                              <td className="px-3 py-2 tabular-nums">{rStats.total}</td>
                              <td className="px-3 py-2 tabular-nums">
                                {rStats.total > 0 ? `${pct(rStats.accuracy)} (${rStats.correct}/${rStats.total})` : "—"}
                              </td>
                              <td className="px-3 py-2 tabular-nums">
                                {lStats && lStats.total > 0
                                  ? `${pct(lStats.accuracy)} (${lStats.correct}/${lStats.total})`
                                  : "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Confusions & Held-Out Errors */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-md border border-border p-3.5 space-y-2 text-xs">
                  <div className="font-medium text-muted-foreground uppercase tracking-wide">
                    Top Held-Out Confusions
                  </div>
                  <div className="space-y-1">
                    <div className="font-medium text-foreground">LLM</div>
                    {llmConfusions.length === 0 ? (
                      <p className="text-muted-foreground">No LLM confusions on held-out.</p>
                    ) : (
                      llmConfusions.map(([pair, cnt]) => (
                        <div key={pair} className="flex justify-between font-mono">
                          <span>{pair}</span>
                          <span>{cnt}</span>
                        </div>
                      ))
                    )}
                  </div>
                  <div className="space-y-1 pt-2 border-t border-border">
                    <div className="font-medium text-foreground">Rules Baseline</div>
                    {rulesConfusions.length === 0 ? (
                      <p className="text-muted-foreground">No rules confusions on held-out.</p>
                    ) : (
                      rulesConfusions.map(([pair, cnt]) => (
                        <div key={pair} className="flex justify-between font-mono">
                          <span>{pair}</span>
                          <span>{cnt}</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>

                <div className="rounded-md border border-border p-3.5 space-y-2 text-xs">
                  <div className="font-medium text-muted-foreground uppercase tracking-wide">
                    Held-Out Errors ({heldErrors.length})
                  </div>
                  {heldErrors.length === 0 ? (
                    <p className="text-muted-foreground py-2">Zero errors on held-out split.</p>
                  ) : (
                    <div className="space-y-1.5 max-h-56 overflow-y-auto">
                      {heldErrors.map((err) => (
                        <div key={err.id} className="rounded bg-secondary/40 px-2.5 py-1.5 flex items-center justify-between gap-2">
                          <div>
                            <span className="font-mono text-muted-foreground mr-1.5">{err.id}</span>
                            <span className="font-medium">{err.app_label}</span>
                          </div>
                          <div className="font-mono text-[11px]">
                            exp <span className="text-emerald-700">{err.expected}</span> · pred{" "}
                            <span className="text-rose-700">{err.predicted}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div className="text-xs text-muted-foreground">
                Re-run command: <code className="font-mono bg-secondary px-1.5 py-0.5 rounded">{clf.rerun_command}</code>
              </div>
            </>
          )}
        </CardContent>
      </Card>

      {/* Section 2: User-Labeled Eval Set */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <UserCheck className="w-4 h-4 text-primary" />
                User-Labeled Corrections Eval Set
              </CardTitle>
              <CardDescription>
                Evaluates rules vs classifier strictly on sessions you manually corrected ({clf?.user_labeled_count ?? 0} labeled session(s) in DB; separate from synthetic splits).
              </CardDescription>
            </div>
            {userEval && (
              <RunMetadataBadges mode={userEval.mode} model={userEval.model} timestamp={userEval.timestamp} />
            )}
          </div>
        </CardHeader>
        <CardContent>
          {!userEval ? (
            <EmptyEvalBox
              title="No stored user-labeled eval result yet"
              note={`Currently ${clf?.user_labeled_count ?? 0} user-corrected session(s) stored in SQLite. Evaluate locally (privacy-gated against cloud titles unless ALLOW_CLOUD_TITLES=true):`}
              command={clf?.user_rerun_command ?? "uv run python -m backend.classify --eval-user"}
            />
          ) : (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="rounded bg-secondary/50 p-3">
                  <div className="text-muted-foreground">Evaluated Corrections</div>
                  <div className="text-lg font-semibold tabular-nums">{userEval.count ?? 0}</div>
                </div>
                <div className="rounded bg-secondary/50 p-3">
                  <div className="text-muted-foreground">Rules Accuracy</div>
                  <div className="text-lg font-semibold tabular-nums">
                    {pct(userEval.rules?.accuracy)} ({userEval.rules?.correct ?? 0}/{userEval.rules?.total ?? 0})
                  </div>
                </div>
                <div className="rounded bg-secondary/50 p-3">
                  <div className="text-muted-foreground">LLM Accuracy</div>
                  <div className="text-lg font-semibold tabular-nums">
                    {userEval.llm
                      ? `${pct(userEval.llm.accuracy)} (${userEval.llm.correct}/${userEval.llm.total})`
                      : "Unavailable"}
                  </div>
                </div>
              </div>
              <div className="text-muted-foreground">
                Re-run command: <code className="font-mono bg-secondary px-1.5 py-0.5 rounded">{clf?.user_rerun_command}</code>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Section 2b: Seed Ground-Truth Sessions Comparison */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <FlaskConical className="w-4 h-4 text-primary" />
                Seed Ground-Truth Session Eval (Same-Generator Synthetic)
              </CardTitle>
              <CardDescription>
                Compares database session categories (rules vs current LLM labels) against the seed&apos;s ground-truth blocks. Larger sample, same synthetic generator as the seed dataset.
              </CardDescription>
            </div>
            {sessionsEval && (
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="warning">Same-generator test</Badge>
                <RunMetadataBadges
                  mode={sessionsEval.mode}
                  model={sessionsEval.model}
                  timestamp={sessionsEval.timestamp}
                />
              </div>
            )}
          </div>
        </CardHeader>
        <CardContent>
          {!sessionsEval ? (
            <EmptyEvalBox
              title="No stored seed session comparison yet"
              note="Run the CLI below to compare classified SQLite sessions against data/synthetic_seed.json blocks:"
              command={clf?.sessions_rerun_command ?? "uv run python -m backend.classify --eval-sessions"}
            />
          ) : (
            <div className="space-y-4 text-xs">
              <div className="rounded-md border border-amber-200 bg-amber-50 px-3.5 py-2 text-amber-900">
                {sessionsEval.dataset_note ?? "Same-generator synthetic evaluation over database sessions vs seed blocks (not independent real-world data)."}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="rounded bg-secondary/50 p-3">
                  <div className="text-muted-foreground">Classified Sample Size</div>
                  <div className="text-lg font-semibold tabular-nums">{sessionsEval.sample_size ?? 0} sessions</div>
                </div>
                <div className="rounded bg-secondary/50 p-3 space-y-0.5">
                  <div className="text-muted-foreground">Rules Accuracy</div>
                  <div className="text-lg font-semibold tabular-nums">
                    {sessionsEval.rules
                      ? `${pct(sessionsEval.rules.accuracy)} (${sessionsEval.rules.correct}/${sessionsEval.rules.total})`
                      : "—"}
                  </div>
                  {sessionsEval.rules?.grouped_accuracy !== undefined && (
                    <div className="text-[11px] text-muted-foreground tabular-nums">
                      Grouped (Deep Work + Debugging): {pct(sessionsEval.rules.grouped_accuracy)} ({sessionsEval.rules.grouped_correct}/{sessionsEval.rules.total})
                    </div>
                  )}
                </div>
                <div className="rounded bg-secondary/50 p-3 space-y-0.5">
                  <div className="text-muted-foreground">Current LLM Accuracy</div>
                  <div className="text-lg font-semibold tabular-nums">
                    {sessionsEval.llm
                      ? `${pct(sessionsEval.llm.accuracy)} (${sessionsEval.llm.correct}/${sessionsEval.llm.total})`
                      : "—"}
                  </div>
                  {sessionsEval.llm?.grouped_accuracy !== undefined && (
                    <div className="text-[11px] text-muted-foreground tabular-nums">
                      Grouped (Deep Work + Debugging): {pct(sessionsEval.llm.grouped_accuracy)} ({sessionsEval.llm.grouped_correct}/{sessionsEval.llm.total})
                    </div>
                  )}
                </div>
              </div>

              {sessionsEval.rules?.per_category && (
                <div className="overflow-x-auto rounded-md border border-border">
                  <table className="w-full text-xs">
                    <thead className="bg-secondary/50 text-left text-muted-foreground">
                      <tr>
                        <th className="px-3 py-2 font-medium">Category</th>
                        <th className="px-3 py-2 font-medium">Sessions</th>
                        <th className="px-3 py-2 font-medium">Rules</th>
                        <th className="px-3 py-2 font-medium">LLM</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border">
                      {Object.entries(sessionsEval.rules.per_category).map(([cat, rStats]) => {
                        const lStats = sessionsEval.llm?.per_category?.[cat];
                        const meta = getCategoryMeta(cat);
                        return (
                          <tr key={cat}>
                            <td className="px-3 py-2 font-medium flex items-center gap-2">
                              <span
                                className="w-2.5 h-2.5 rounded-full inline-block"
                                style={{ backgroundColor: meta.color }}
                              />
                              {meta.label}
                            </td>
                            <td className="px-3 py-2 tabular-nums">{rStats.total}</td>
                            <td className="px-3 py-2 tabular-nums">
                              {rStats.total > 0 ? `${pct(rStats.accuracy)} (${rStats.correct}/${rStats.total})` : "—"}
                            </td>
                            <td className="px-3 py-2 tabular-nums">
                              {lStats && lStats.total > 0
                                ? `${pct(lStats.accuracy)} (${lStats.correct}/${lStats.total})`
                                : "—"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="rounded-md border border-border p-3 space-y-1">
                  <div className="font-medium text-muted-foreground uppercase tracking-wide">Top LLM Confusions</div>
                  {Object.entries(sessionsEval.llm?.confusions ?? {}).slice(0, 6).length === 0 ? (
                    <p className="text-muted-foreground">None.</p>
                  ) : (
                    Object.entries(sessionsEval.llm?.confusions ?? {}).slice(0, 6).map(([pair, cnt]) => (
                      <div key={pair} className="flex justify-between font-mono">
                        <span>{pair}</span>
                        <span>{cnt}</span>
                      </div>
                    ))
                  )}
                </div>
                <div className="rounded-md border border-border p-3 space-y-1">
                  <div className="font-medium text-muted-foreground uppercase tracking-wide">Top Rules Confusions</div>
                  {Object.entries(sessionsEval.rules?.confusions ?? {}).slice(0, 6).length === 0 ? (
                    <p className="text-muted-foreground">None.</p>
                  ) : (
                    Object.entries(sessionsEval.rules?.confusions ?? {}).slice(0, 6).map(([pair, cnt]) => (
                      <div key={pair} className="flex justify-between font-mono">
                        <span>{pair}</span>
                        <span>{cnt}</span>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="text-muted-foreground">
                Re-run command: <code className="font-mono bg-secondary px-1.5 py-0.5 rounded">{clf?.sessions_rerun_command}</code>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Section 3: Agent 9-Question Eval */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Bot className="w-4 h-4 text-primary" />
                Agent 9-Question Eval
              </CardTitle>
              <CardDescription>
                Tool arguments, numeric grounding against tool responses, retrieval, plan constraints, and injection safety.
              </CardDescription>
            </div>
            {agentData?.available && (
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant={agentData.all_passed ? "success" : "destructive"}>
                  {agentData.passed_count}/{agentData.total_count} passed
                </Badge>
                <RunMetadataBadges mode={agentData.mode} model={agentData.model} timestamp={agentData.timestamp} />
              </div>
            )}
          </div>
        </CardHeader>
        <CardContent>
          {agentQuery.isLoading ? (
            <Skeleton className="h-32 w-full" />
          ) : agentQuery.isError ? (
            <div className="text-sm text-destructive">Failed to load agent evaluation endpoint.</div>
          ) : !agentData?.available ? (
            <EmptyEvalBox
              title="No stored 9-question agent eval result yet"
              note="Run the live agent eval suite to write data/eval_results/agent.json:"
              command={agentData?.rerun_command ?? '$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k test_eval_agent_numeric_consistency'}
            />
          ) : (
            <div className="space-y-3">
              <div className="overflow-x-auto rounded-md border border-border">
                <table className="w-full text-xs">
                  <thead className="bg-secondary/50 text-left text-muted-foreground">
                    <tr>
                      <th className="px-3 py-2 font-medium">Question</th>
                      <th className="px-3 py-2 font-medium">Status</th>
                      <th className="px-3 py-2 font-medium">Expected Tools</th>
                      <th className="px-3 py-2 font-medium">Actual Tools</th>
                      <th className="px-3 py-2 font-medium">Headline vs Ground Truth</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border">
                    {(agentData.questions ?? []).map((q) => (
                      <tr key={q.id}>
                        <td className="px-3 py-2 align-top max-w-xs">
                          <div className="font-mono text-[11px] text-muted-foreground">{q.id}</div>
                          <div className="font-medium text-foreground">{q.question}</div>
                        </td>
                        <td className="px-3 py-2 align-top">
                          {q.passed ? (
                            <Badge variant="success" className="gap-1">
                              <CheckCircle2 className="w-3 h-3" /> Pass
                            </Badge>
                          ) : (
                            <Badge variant="destructive" className="gap-1">
                              <XCircle className="w-3 h-3" /> Fail
                            </Badge>
                          )}
                        </td>
                        <td className="px-3 py-2 align-top font-mono text-[11px] text-muted-foreground max-w-xs break-words">
                          {q.expected_tools}
                        </td>
                        <td className="px-3 py-2 align-top font-mono text-[11px] max-w-xs break-words">
                          {(q.actual_tools ?? []).join(", ") || "—"}
                        </td>
                        <td className="px-3 py-2 align-top text-[11px]">
                          <div>
                            <span className="text-muted-foreground">Actual:</span> {q.headline_actual}
                          </div>
                          <div>
                            <span className="text-muted-foreground">Truth:</span> {q.headline_ground_truth}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="text-xs text-muted-foreground">
                Re-run command: <code className="font-mono bg-secondary px-1.5 py-0.5 rounded">{agentData.rerun_command}</code>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Section 4: Reflection Gate */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Brain className="w-4 h-4 text-primary" />
                Reflection Gate Eval
              </CardTitle>
              <CardDescription>
                Verifies reflection discovers the 21-day morning vs afternoon focus drop without leaking titles and stores validated evidence, computed confidence, and `params`.
              </CardDescription>
            </div>
            {reflectData?.available && (
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant={reflectData.passed ? "success" : "destructive"}>
                  {reflectData.passed ? "Pass" : "Fail"}
                </Badge>
                <RunMetadataBadges mode={reflectData.mode} model={reflectData.model} timestamp={reflectData.timestamp} />
              </div>
            )}
          </div>
        </CardHeader>
        <CardContent>
          {reflectQuery.isLoading ? (
            <Skeleton className="h-24 w-full" />
          ) : reflectQuery.isError ? (
            <div className="text-sm text-destructive">Failed to load reflection evaluation endpoint.</div>
          ) : !reflectData?.available ? (
            <EmptyEvalBox
              title="No stored reflection gate result yet"
              note="Run the reflection gate eval to write data/eval_results/reflection.json:"
              command={reflectData?.rerun_command ?? '$env:RUN_LIVE_AGENT_EVALS="true"; uv run pytest -v -k test_eval_reflection_live'}
            />
          ) : (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="rounded bg-secondary/50 p-2.5">
                  <div className="text-muted-foreground">Morning / Afternoon Avg</div>
                  <div className="text-base font-semibold tabular-nums">
                    {reflectData.morning_focus_minutes ?? "—"}m / {reflectData.afternoon_focus_minutes ?? "—"}m
                  </div>
                </div>
                <div className="rounded bg-secondary/50 p-2.5">
                  <div className="text-muted-foreground">Applied / Dropped</div>
                  <div className="text-base font-semibold tabular-nums">
                    {reflectData.applied_count} / {reflectData.dropped_count}
                  </div>
                </div>
                <div className="rounded bg-secondary/50 p-2.5">
                  <div className="text-muted-foreground">Computed Confidence</div>
                  <div className="text-base font-semibold tabular-nums">
                    {reflectData.confidence !== null && reflectData.confidence !== undefined
                      ? `${(reflectData.confidence * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
                <div className="rounded bg-secondary/50 p-2.5">
                  <div className="text-muted-foreground">Computed Params</div>
                  <div className="font-mono text-[11px]">
                    {reflectData.params ? JSON.stringify(reflectData.params) : "none"}
                  </div>
                </div>
              </div>
              {reflectData.note && (
                <div className="rounded border border-border p-3">
                  <span className="font-medium text-muted-foreground mr-1.5">Persisted note:</span>
                  <span className="text-foreground">{reflectData.note}</span>
                </div>
              )}
              <div className="text-muted-foreground">
                Re-run command: <code className="font-mono bg-secondary px-1.5 py-0.5 rounded">{reflectData.rerun_command}</code>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
