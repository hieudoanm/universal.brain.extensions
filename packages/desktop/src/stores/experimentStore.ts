import { create } from 'zustand';
import type { ExperimentCompare, ExperimentRecord } from '../types';
import { engineCall } from '../services/backend';
import { useProjectStore } from './projectStore';

export interface ExperimentParams {
  embedding_path: string;
  model: string;
  split: string;
  test_size: number;
  seed: number;
  label_source: string;
  event_policy?: string;
  include_codes?: string[];
  groups?: string[];
  cv_folds: number;
}

interface ExperimentState {
  experiments: ExperimentRecord[];
  running: boolean;
  error: string | null;
  lastResult: ExperimentRecord | null;
  compareResult: ExperimentCompare | null;
  comparing: boolean;
  refresh: () => Promise<void>;
  run: (params: ExperimentParams) => Promise<void>;
  compare: (a: string, b: string) => Promise<void>;
}

export const useExperimentStore = create<ExperimentState>((set, get) => ({
  experiments: [],
  running: false,
  error: null,
  lastResult: null,
  compareResult: null,
  comparing: false,
  refresh: async () => {
    const project = useProjectStore.getState().current;
    if (!project) {
      set({ experiments: [] });
      return;
    }
    try {
      const experiments = await engineCall<ExperimentRecord[]>(
        'experiments.list',
        {
          project_root: project.root_path,
        }
      );
      set({ experiments });
    } catch (e) {
      set({ error: String(e) });
    }
  },
  run: async (params) => {
    const project = useProjectStore.getState().current;
    if (!project) return;
    set({ running: true, error: null, lastResult: null });
    try {
      const record = await engineCall<ExperimentRecord>('experiments.run', {
        project_root: project.root_path,
        ...params,
      });
      set({ lastResult: record });
      await get().refresh();
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ running: false });
    }
  },
  compare: async (a, b) => {
    const project = useProjectStore.getState().current;
    if (!project) return;
    set({ comparing: true, error: null, compareResult: null });
    try {
      const result = await engineCall<ExperimentCompare>(
        'experiments.compare',
        { project_root: project.root_path, a, b }
      );
      set({ compareResult: result });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ comparing: false });
    }
  },
}));
