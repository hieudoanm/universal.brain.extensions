import { create } from 'zustand';
import type {
  PreviewMeta,
  RecordingEntry,
  RecordingInfo,
  ValidationReport,
} from '../types';
import {
  engineCall,
  pickRecordingFile,
  readBinaryFile,
} from '../services/backend';
import { parseNpy } from '../services/npy';
import { useProjectStore } from './projectStore';

interface DatasetState {
  recordings: RecordingEntry[];
  selected: RecordingEntry | null;
  info: RecordingInfo | null;
  validation: ValidationReport | null;
  // Channels chosen for preview; empty = engine default (all, capped client-side).
  previewChannels: string[];
  preview: { meta: PreviewMeta; data: Float32Array } | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  importRecording: () => Promise<void>;
  select: (rec: RecordingEntry | null) => Promise<void>;
  togglePreviewChannel: (name: string) => void;
  runPreview: () => Promise<void>;
}

export const useDatasetStore = create<DatasetState>((set, get) => ({
  recordings: [],
  selected: null,
  info: null,
  validation: null,
  previewChannels: [],
  preview: null,
  loading: false,
  error: null,

  refresh: async () => {
    const project = useProjectStore.getState().current;
    if (!project) {
      set({ recordings: [] });
      return;
    }
    set({ loading: true, error: null });
    try {
      const recordings = await engineCall<RecordingEntry[]>(
        'datasets.list_recordings',
        { project_root: project.root_path }
      );
      set({ recordings });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },

  importRecording: async () => {
    const project = useProjectStore.getState().current;
    if (!project) return;
    const source = await pickRecordingFile();
    if (!source) return;
    set({ loading: true, error: null });
    try {
      await engineCall('datasets.import_file', {
        project_root: project.root_path,
        source_path: source,
      });
      await get().refresh();
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },

  select: async (rec) => {
    set({
      selected: rec,
      info: null,
      validation: null,
      preview: null,
      previewChannels: [],
      error: null,
    });
    if (!rec) return;
    set({ loading: true });
    try {
      const [info, validation] = await Promise.all([
        engineCall<RecordingInfo>('datasets.inspect', { path: rec.path }),
        engineCall<ValidationReport>('datasets.validate', { path: rec.path }),
      ]);
      // Default preview selection: up to 20 non-bad channels + all bads flagged.
      const good = info.channel_names.filter((c) => !info.bads.includes(c));
      set({
        info,
        validation,
        previewChannels: [...good.slice(0, 20), ...info.bads.slice(0, 5)],
      });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },

  togglePreviewChannel: (name) =>
    set((s) => ({
      previewChannels: s.previewChannels.includes(name)
        ? s.previewChannels.filter((c) => c !== name)
        : [...s.previewChannels, name],
    })),

  runPreview: async () => {
    const { selected, previewChannels } = get();
    if (!selected) return;
    set({ loading: true, error: null });
    try {
      const meta = await engineCall<PreviewMeta>('datasets.preview', {
        path: selected.path,
        channel_names: previewChannels.length ? previewChannels : undefined,
        max_samples: 4000,
      });
      const buf = await readBinaryFile(meta.npy_path);
      const { data } = parseNpy(buf);
      set({ preview: { meta, data } });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },
}));
