import { create } from 'zustand';
import type { BenchmarkInfo, BenchmarkRun } from '../types';
import { engineCall } from '../services/backend';
import { useProjectStore } from './projectStore';

interface BenchmarkState {
  info: BenchmarkInfo | null;
  runs: BenchmarkRun[];
  running: boolean;
  error: string | null;
  refreshInfo: () => Promise<void>;
  refreshRuns: () => Promise<void>;
  run: (params: {
    device: string;
    tasks: string[];
    models?: string[];
    debug: boolean;
    download?: boolean;
  }) => Promise<void>;
}

export const useBenchmarkStore = create<BenchmarkState>((set, get) => ({
  info: null,
  runs: [],
  running: false,
  error: null,
  refreshInfo: async () => {
    try {
      set({ info: await engineCall<BenchmarkInfo>('benchmarks.info') });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  refreshRuns: async () => {
    const project = useProjectStore.getState().current;
    if (!project) {
      set({ runs: [] });
      return;
    }
    try {
      set({
        runs: await engineCall<BenchmarkRun[]>('benchmarks.list', {
          project_root: project.root_path,
        }),
      });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  run: async ({ device, tasks, models, debug, download = false }) => {
    const project = useProjectStore.getState().current;
    if (!project) return;
    set({ running: true, error: null });
    try {
      await engineCall('benchmarks.run', {
        project_root: project.root_path,
        device,
        tasks,
        models: models?.length ? models : null,
        debug,
        download,
      });
      await get().refreshRuns();
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ running: false });
    }
  },
}));
