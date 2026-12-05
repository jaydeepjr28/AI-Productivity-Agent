import { useState } from "react";
import Today from "./pages/Today";

const TABS = [
  { id: "today", label: "Today", phase: "Phase 3" },
  { id: "chat", label: "Chat", phase: "Phase 6" },
  { id: "plan", label: "Plan & Memory", phase: "Phase 7" },
  { id: "evals", label: "Evals", phase: "Phase 8" },
  { id: "review", label: "Review", phase: "Phase 8" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<TabId>("today");
  const current = TABS.find((t) => t.id === tab)!;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border bg-card px-6 py-3.5">
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-lg font-semibold tracking-tight">AI Productivity Agent</h1>
            <p className="text-xs text-muted-foreground">Local Windows Activity Intelligence</p>
          </div>
          <nav className="flex flex-wrap gap-1.5">
            {TABS.map((t) => (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3 py-1.5 rounded-md text-sm font-medium transition-colors cursor-pointer ${
                  tab === t.id
                    ? "bg-primary text-primary-foreground"
                    : "bg-secondary text-secondary-foreground hover:bg-muted"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main className="max-w-6xl mx-auto p-6">
        {tab === "today" ? (
          <Today />
        ) : (
          <div className="rounded-lg border border-border bg-card p-6">
            <h2 className="text-base font-medium">{current.label}</h2>
            <p className="text-sm text-muted-foreground mt-1">
              Scheduled for {current.phase}.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
