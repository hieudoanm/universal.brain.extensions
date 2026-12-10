import { useEffect, useState } from 'react';
import {
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom';
import { subscribeEngineEvents } from '../services/backend';
import { useApplicationStore } from '../stores/applicationStore';
import { useJobStore } from '../stores/jobStore';
import type { JobState } from '../types';
import { Sidebar, NAV_ITEMS } from '../components/navigation/Sidebar';
import { StatusBar } from '../components/layout/StatusBar';
import { CommandPalette } from '../components/common/CommandPalette';
import { OverviewPage } from '../features/overview/OverviewPage';
import { DataExplorerPage } from '../features/datasets/DataExplorerPage';
import { ModelLaboratoryPage } from '../features/models/ModelLaboratoryPage';
import { BrainExplorerPage } from '../features/brain-explorer/BrainExplorerPage';
import { VisualAnalyticsPage } from '../features/analytics/VisualAnalyticsPage';
import { ExperimentStudioPage } from '../features/experiments/ExperimentStudioPage';
import { ReportsPage } from '../features/reports/ReportsPage';

export function Shell() {
  const navigate = useNavigate();
  const location = useLocation();
  const collapsed = useApplicationStore((s) => s.sidebarCollapsed);
  const toggleSidebar = useApplicationStore((s) => s.toggleSidebar);
  const refreshHealth = useApplicationStore((s) => s.refreshHealth);
  const refreshStats = useApplicationStore((s) => s.refreshStats);
  const restartWorker = useApplicationStore((s) => s.restartWorker);
  const setJobState = useJobStore((s) => s.setState);
  const [paletteOpen, setPaletteOpen] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // Initial load + polling.
  useEffect(() => {
    void refreshHealth();
    void refreshStats();
    const healthTimer = setInterval(() => void refreshHealth(), 10_000);
    const statsTimer = setInterval(() => void refreshStats(), 5_000);
    return () => {
      clearInterval(healthTimer);
      clearInterval(statsTimer);
    };
  }, [refreshHealth, refreshStats]);

  // Engine event stream → job store.
  useEffect(() => {
    return subscribeEngineEvents((event) => {
      if (event.job_id && event.type === 'job.state') {
        const data = event.data as {
          state: JobState;
          progress?: number;
          detail?: string;
          error?: string;
        };
        setJobState(event.job_id, data.state, {
          progress: data.progress ?? null,
          detail: data.detail ?? null,
          error: data.error ?? null,
        });
      }
    });
  }, [setJobState]);

  const current =
    NAV_ITEMS.find(
      (n) =>
        location.pathname === n.path ||
        (n.path !== '/' && location.pathname.startsWith(n.path))
    )?.id ?? 'overview';

  return (
    <div className="bg-base-100 text-base-content flex h-full flex-col">
      <div className="flex min-h-0 flex-1">
        <Sidebar
          collapsed={collapsed}
          current={current}
          onToggle={toggleSidebar}
          onNavigate={(id) => {
            const item = NAV_ITEMS.find((n) => n.id === id);
            if (item) navigate(item.path);
          }}
        />
        <main className="min-w-0 flex-1 overflow-y-auto">
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/data" element={<DataExplorerPage />} />
            <Route path="/brain" element={<BrainExplorerPage />} />
            <Route path="/models" element={<ModelLaboratoryPage />} />
            <Route path="/experiments" element={<ExperimentStudioPage />} />
            <Route path="/analytics" element={<VisualAnalyticsPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
      <StatusBar />
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onRestartEngine={() => void restartWorker()}
      />
    </div>
  );
}
