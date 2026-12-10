import { create } from 'zustand';
import type { SystemStats, WorkerHealth } from '../types';
import { restartWorker, systemStats, workerHealth } from '../services/backend';

interface ApplicationState {
  health: WorkerHealth | null;
  stats: SystemStats | null;
  sidebarCollapsed: boolean;
  refreshHealth: () => Promise<void>;
  refreshStats: () => Promise<void>;
  restartWorker: () => Promise<void>;
  toggleSidebar: () => void;
  setSidebarCollapsed: (v: boolean) => void;
}

export const useApplicationStore = create<ApplicationState>((set) => ({
  health: null,
  stats: null,
  sidebarCollapsed: false,
  refreshHealth: async () => {
    try {
      set({ health: await workerHealth() });
    } catch {
      set({
        health: {
          status: 'error',
          python_version: null,
          packages: {},
          detail: 'Backend unreachable',
        },
      });
    }
  },
  refreshStats: async () => {
    try {
      set({ stats: await systemStats() });
    } catch {
      /* stats are best-effort */
    }
  },
  restartWorker: async () => {
    await restartWorker();
    await useApplicationStore.getState().refreshHealth();
  },
  toggleSidebar: () => set((s) => ({ sidebarCollapsed: !s.sidebarCollapsed })),
  setSidebarCollapsed: (v) => set({ sidebarCollapsed: v }),
}));
