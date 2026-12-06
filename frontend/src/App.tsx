import { useState } from "react";
import Chat from "./pages/Chat";
import Evals from "./pages/Evals";
import PlanMemory from "./pages/PlanMemory";
import Review from "./pages/Review";
import Today from "./pages/Today";

const TABS = [
  { id: "today", label: "Today" },
  { id: "chat", label: "Chat" },
  { id: "plan-memory", label: "Plan & Memory" },
  { id: "review", label: "Review" },
  { id: "evals", label: "Evals" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<TabId>("today");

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
        ) : tab === "chat" ? (
          <Chat />
        ) : tab === "plan-memory" ? (
          <PlanMemory />
        ) : tab === "review" ? (
          <Review />
        ) : (
          <Evals />
        )}
      </main>
    </div>
  );
}
