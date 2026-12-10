import { create } from 'zustand';
import type {
  InferenceResult,
  ModelCatalogue,
  ModelDevice,
  ModelDownloadState
} from '../types';
import { engineCall, subscribeEngineEvents } from '../services/backend';
import { useJobStore } from './jobStore';

interface DownloadProgress {
  repo: string;
  done: number;
  total: number | null;
}

interface ModelState {
  catalogue: ModelCatalogue | null;
  status: Record<string, ModelDownloadState>;
  downloads: Record<string, DownloadProgress>;
  inference: {
    running: boolean;
    jobId: string | null;
    stage: string;
    fraction: number;
    detail: string | null;
    result: InferenceResult | null;
    error: string | null;
  };
  refresh: () => Promise<void>;
  download: (size: string) => Promise<void>;
  cancel: (jobId: string) => Promise<void>;
  runInference: (params: {
    recording_path: string;
    size: string;
    device: ModelDevice;
    duration?: number;
    max_windows?: number;
  }) => Promise<void>;
}

export const useModelStore = create<ModelState>((set, get) => ({
  catalogue: null,
  status: {},
  downloads: {},
  inference: {
    running: false,
    jobId: null,
    stage: '',
    fraction: 0,
    detail: null,
    result: null,
    error: null
  },

  refresh: async () => {
    try {
      const [catalogue, status] = await Promise.all([
        engineCall<ModelCatalogue>('models.catalogue'),
        engineCall<{ models: Record<string, ModelDownloadState> }>(
          'models.status'
        )
      ]);
      set({ catalogue, status: status.models });
    } catch (e) {
      console.error('model refresh failed', e);
    }
  },

  cancel: async (jobId) => {
    try {
      await engineCall('jobs.cancel', { job_id: jobId });
    } catch (e) {
      console.error('cancel failed', e);
    }
  },

  download: async (size) => {
    const jobId = crypto.randomUUID();
    useJobStore.getState().upsert({
      id: jobId,
      kind: 'models.download',
      label: `Download UB ${size}`,
      state: 'running',
      progress: null,
      detail: null,
      started_at: new Date().toISOString(),
      finished_at: null,
      error: null
    });
    set((s) => ({
      downloads: { ...s.downloads, [size]: { repo: '', done: 0, total: null } }
    }));
    try {
      await engineCall('models.download', { size, job_id: jobId });
      await get().refresh();
    } catch (e) {
      console.error('download failed', e);
    } finally {
      set((s) => {
        const { [size]: _dropped, ...rest } = s.downloads;
        return { downloads: rest };
      });
    }
  },

  runInference: async ({
    recording_path,
    size,
    device,
    duration = 8,
    max_windows = 32
  }) => {
    const jobId = crypto.randomUUID();
    useJobStore.getState().upsert({
      id: jobId,
      kind: 'models.inference',
      label: `UB ${size} inference`,
      state: 'running',
      progress: null,
      detail: null,
      started_at: new Date().toISOString(),
      finished_at: null,
      error: null
    });
    set({
      inference: {
        running: true,
        jobId,
        stage: 'queued',
        fraction: 0,
        detail: null,
        result: null,
        error: null
      }
    });
    const un = subscribeEngineEvents((event) => {
      if (event.type !== 'models.inference.progress') return;
      const d = event.data as {
        stage: string;
        fraction: number;
        detail: string | null;
      };
      set((s) => ({
        inference: {
          ...s.inference,
          stage: d.stage,
          fraction: d.fraction,
          detail: d.detail
        }
      }));
    });
    try {
      const result = await engineCall<InferenceResult>('models.inference', {
        recording_path,
        size,
        device,
        duration,
        max_windows,
        job_id: jobId
      });
      set((s) => ({ inference: { ...s.inference, running: false, result } }));
    } catch (e) {
      const msg = String(e);
      set((s) => ({
        inference: { ...s.inference, running: false, error: msg }
      }));
      if (msg.includes('JobCancelled')) {
        useJobStore
          .getState()
          .setState(jobId, 'cancelled', {
            finished_at: new Date().toISOString()
          });
      } else {
        useJobStore.getState().setState(jobId, 'failed', {
          finished_at: new Date().toISOString(),
          error: msg
        });
      }
    } finally {
      un();
    }
  }
}));

// Wire download progress events once.
let wired = false;
export function initModelEvents() {
  if (wired) return;
  wired = true;
  subscribeEngineEvents((event) => {
    if (event.type !== 'models.download.progress') return;
    const d = event.data as { size: string } & DownloadProgress;
    useModelStore.setState((s) => ({
      downloads: {
        ...s.downloads,
        [d.size]: { repo: d.repo, done: d.done, total: d.total ?? null }
      }
    }));
  });
}
