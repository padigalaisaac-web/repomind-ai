"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { BarChart3, Code2, MessageSquareCode } from "lucide-react";

import { checkBackendHealth } from "@/lib/api";

export function Navbar() {
  const pathname = usePathname();
  const [healthy, setHealthy] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      const ok = await checkBackendHealth();
      if (active) setHealthy(ok);
    };
    poll();
    const timer = setInterval(poll, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-2.5 text-zinc-100">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-400 ring-1 ring-emerald-500/30">
              <Code2 className="h-4 w-4" />
            </span>
            <div className="flex flex-col">
              <span className="text-sm font-semibold leading-tight tracking-tight">
                RepoMind-AI
              </span>
              <span className="hidden text-[10px] text-zinc-400 sm:block">
                Codebase Q&amp;A Assistant
              </span>
            </div>
          </Link>

          <nav className="flex items-center gap-1">
            <Link
              href="/"
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                pathname === "/"
                  ? "bg-zinc-800 text-zinc-100"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`}
            >
              <MessageSquareCode className="h-3.5 w-3.5" />
              Ask &amp; Explore
            </Link>
            <Link
              href="/evals"
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                pathname === "/evals"
                  ? "bg-zinc-800 text-zinc-100"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Search Quality
            </Link>
          </nav>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 ring-1 ${
              healthy === true
                ? "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30"
                : healthy === false
                  ? "bg-rose-500/10 text-rose-300 ring-rose-500/30"
                  : "bg-zinc-800/70 text-zinc-400 ring-zinc-700"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                healthy === true
                  ? "bg-emerald-400"
                  : healthy === false
                    ? "bg-rose-400"
                    : "bg-zinc-400"
              }`}
            />
            {healthy === true
              ? "Ready"
              : healthy === false
                ? "Backend Offline"
                : "Connecting..."}
          </span>
        </div>
      </div>
    </header>
  );
}
