import React, { useCallback, useEffect, useState } from 'react';
import { Link, NavLink, Outlet } from 'react-router-dom';
import {
  Activity,
  Database,
  ExternalLink,
  GitBranch,
  GitCompareArrows,
  Lock,
  Radio,
  RefreshCw,
  Trophy,
} from 'lucide-react';
import { api } from '../api/client';
import type { HealthResponse } from '../types/arena';

const NINEROUTER_UI_URL = import.meta.env.VITE_NINEROUTER_URL || 'http://localhost:20128';

export const Layout: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState(false);

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const data = await api.getHealth();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealthError(true);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
    const timer = window.setInterval(loadHealth, 30000);
    return () => window.clearInterval(timer);
  }, [loadHealth]);

  const dbOk =
    !healthError &&
    health !== null &&
    (health.database === 'connected' ||
      health.database === 'ok' ||
      health.database === 'healthy' ||
      health.database === true);

  const pgvectorOk = Boolean(health?.pgvector?.installed);
  const routerOk = Boolean(health?.nine_router?.reachable);
  const routerAuthed = Boolean(health?.nine_router?.authenticated ?? routerOk);
  const routerModel = health?.nine_router?.default_model || null;
  const vaultSealed = Boolean(
    health?.sealed_eval_vault?.sealed && health?.sealed_eval_vault?.mounted
  );

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
      isActive
        ? 'bg-indigo-500/20 text-white ring-1 ring-inset ring-indigo-400/40'
        : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
    }`;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Primary Top Command Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-800 bg-slate-950/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-6">
            <Link to="/" className="flex items-center gap-2.5 group">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-sm ring-1 ring-white/15">
                <Activity className="h-4 w-4" />
              </div>
              <div className="leading-tight">
                <div className="flex items-center gap-1.5 text-sm font-semibold tracking-tight text-white">
                  DevFlow Arena
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[10px] font-medium text-indigo-300 ring-1 ring-inset ring-indigo-400/30">
                    T-079
                  </span>
                </div>
                <div className="hidden text-[11px] text-slate-400 sm:block">
                  Agent Benchmark &amp; Evolution Suite
                </div>
              </div>
            </Link>

            <nav className="flex items-center gap-1" aria-label="Primary Navigation">
              <NavLink to="/" end className={navLinkClass}>
                <Trophy className="h-3.5 w-3.5" />
                <span>Leaderboard</span>
              </NavLink>
              <NavLink to="/evolution" className={navLinkClass}>
                <GitBranch className="h-3.5 w-3.5" />
                <span>Evolution Tree</span>
              </NavLink>
              <NavLink to="/compare" className={navLinkClass}>
                <GitCompareArrows className="h-3.5 w-3.5" />
                <span>Compare</span>
              </NavLink>
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            <a
              href={NINEROUTER_UI_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-indigo-400/50 hover:bg-slate-800 hover:text-white"
            >
              <Radio className="h-3.5 w-3.5 text-indigo-400" />
              <span className="hidden sm:inline">9router Gateway</span>
              <span className="sm:hidden">9router</span>
              <ExternalLink className="h-3 w-3 text-slate-400" />
            </a>
          </div>
        </div>

        {/* Live System Telemetry Strip */}
        <div className="border-t border-slate-800/80 bg-slate-900/95">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-1.5 text-xs sm:px-6">
            <div className="flex flex-wrap items-center gap-2">
              {/* DB + pgvector */}
              <div
                title={
                  health
                    ? `Database: ${String(health.database)} | pgvector: ${
                        health.pgvector.installed ? health.pgvector.version ?? 'installed' : 'missing'
                      }`
                    : 'Checking database health...'
                }
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11px] ring-1 ring-inset ${
                  healthLoading && !health
                    ? 'bg-slate-800 text-slate-400 ring-slate-700'
                    : dbOk && pgvectorOk
                    ? 'bg-emerald-950/60 text-emerald-300 ring-emerald-500/30'
                    : 'bg-rose-950/60 text-rose-300 ring-rose-500/30'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    dbOk && pgvectorOk ? 'bg-emerald-400' : healthLoading ? 'bg-slate-400' : 'bg-rose-400'
                  }`}
                />
                <Database className="h-3 w-3 opacity-80" />
                <span>
                  DB + pgvector
                  {health?.pgvector?.version ? ` v${health.pgvector.version}` : ''}
                </span>
              </div>

              {/* 9router */}
              <div
                title={
                  health?.nine_router
                    ? `9router (${health.nine_router.url}) · HTTP ${
                        health.nine_router.status_code ?? 'unreachable'
                      }${
                        health.nine_router.model_count != null
                          ? ` · ${health.nine_router.model_count} models`
                          : ''
                      }${routerModel ? ` · Default: ${routerModel}` : ''}`
                    : 'Checking 9router gateway...'
                }
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11px] ring-1 ring-inset ${
                  healthLoading && !health
                    ? 'bg-slate-800 text-slate-400 ring-slate-700'
                    : routerOk && routerAuthed
                    ? 'bg-emerald-950/60 text-emerald-300 ring-emerald-500/30'
                    : 'bg-amber-950/60 text-amber-300 ring-amber-500/30'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    routerOk && routerAuthed
                      ? 'bg-emerald-400'
                      : healthLoading
                      ? 'bg-slate-400'
                      : 'bg-amber-400'
                  }`}
                />
                <Radio className="h-3 w-3 opacity-80" />
                <span>
                  9router{' '}
                  {routerOk && routerAuthed
                    ? routerModel
                      ? `Online · ${routerModel}`
                      : 'Online'
                    : routerOk
                    ? 'Auth Required'
                    : 'Standby'}
                </span>
              </div>

              {/* Sealed Eval Vault */}
              <div
                title={
                  health?.sealed_eval_vault
                    ? `Mounted: ${health.sealed_eval_vault.mounted} · Read-only: ${health.sealed_eval_vault.read_only} · Datasets: ${health.sealed_eval_vault.dataset_count}`
                    : 'Checking Sealed Eval Vault...'
                }
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[11px] ring-1 ring-inset ${
                  healthLoading && !health
                    ? 'bg-slate-800 text-slate-400 ring-slate-700'
                    : vaultSealed
                    ? 'bg-violet-950/70 text-violet-200 ring-violet-400/35'
                    : 'bg-amber-950/60 text-amber-300 ring-amber-500/30'
                }`}
              >
                <Lock className="h-3 w-3 text-violet-300" />
                <span>
                  Sealed Eval Vault
                  {health?.sealed_eval_vault
                    ? ` (${health.sealed_eval_vault.dataset_count} splits · RO)`
                    : ''}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-3 text-[11px] text-slate-400">
              {healthError && (
                <span className="text-rose-300 font-medium">API unreachable — retrying</span>
              )}
              <button
                type="button"
                onClick={loadHealth}
                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-slate-400 transition-colors hover:bg-slate-800 hover:text-slate-200"
                title="Refresh system health"
              >
                <RefreshCw className={`h-3 w-3 ${healthLoading ? 'animate-spin' : ''}`} />
                <span className="hidden sm:inline">Status</span>
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-6 sm:px-6">
        <Outlet />
      </main>

      {/* Subtle Footer */}
      <footer className="border-t border-slate-200 bg-white/70">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-slate-500 sm:px-6">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-slate-700">DevFlow Agent Benchmark Arena</span>
            <span>·</span>
            <span>English-only evaluation suite · Immutable versioning · N=3 trials</span>
          </div>
          <div className="font-mono text-[11px] text-slate-400">
            Eval ranking strictly isolated inside read-only Sealed Eval Vault
          </div>
        </div>
      </footer>
    </div>
  );
};
