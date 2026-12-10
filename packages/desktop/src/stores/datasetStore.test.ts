import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  engineCall,
  pickRecordingFile,
  readBinaryFile,
} from '../services/backend';
import { parseNpy } from '../services/npy';
import { useDatasetStore } from './datasetStore';
import { useProjectStore } from './projectStore';
import type { PreviewMeta, RecordingEntry, RecordingInfo } from '../types';

vi.mock('../services/backend', () => ({
  engineCall: vi.fn(),
  pickRecordingFile: vi.fn(),
  readBinaryFile: vi.fn(),
}));

vi.mock('../services/npy', () => ({
  parseNpy: vi.fn(() => ({ data: new Float32Array([1, 2, 3]) })),
}));

const callMock = vi.mocked(engineCall);
const pickMock = vi.mocked(pickRecordingFile);
const binMock = vi.mocked(readBinaryFile);

const project = {
  id: 'p1',
  name: 'proj',
  root_path: '/tmp/proj',
  created_at: '2026-01-01',
  modified_at: '2026-01-01',
  description: null,
};

const rec: RecordingEntry = {
  path: '/tmp/proj/recordings/a_raw.fif',
  name: 'a_raw.fif',
  size_bytes: 1024,
  format: 'fif',
};

const info: RecordingInfo = {
  path: rec.path,
  name: 'a_raw.fif',
  format: 'fif',
  kind: 'timeseries',
  sfreq: 1000,
  n_times: 1000,
  duration_s: 1,
  n_channels: 3,
  channel_names: ['Fp1', 'Fp2', 'bad1'],
  channel_types: { eeg: 3 },
  bads: ['bad1'],
  meas_date: '',
  description: '',
  highpass: 0.1,
  lowpass: 100,
  size_bytes: 1024,
};

const meta: PreviewMeta = {
  npy_path: '/tmp/proj/preview.npy',
  shape: [2, 100],
  sfreq: 1000,
  original_sfreq: 1000,
  decimation: 1,
  t_start: 0,
  duration_s: 0.1,
  channel_names: ['Fp1', 'Fp2'],
  bads: [],
  units: 'V',
};

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useDatasetStore.setState({
    recordings: [],
    selected: null,
    info: null,
    previewChannels: [],
    preview: null,
    loading: false,
    error: null,
  });
});

describe('datasetStore.refresh', () => {
  it('clears recordings when no project is open', async () => {
    useDatasetStore.setState({ recordings: [rec] });
    await useDatasetStore.getState().refresh();
    expect(useDatasetStore.getState().recordings).toEqual([]);
    expect(callMock).not.toHaveBeenCalled();
  });

  it('loads recordings for the current project', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockResolvedValue([rec]);
    await useDatasetStore.getState().refresh();
    expect(callMock).toHaveBeenCalledWith('datasets.list_recordings', {
      project_root: '/tmp/proj',
    });
    expect(useDatasetStore.getState().recordings).toEqual([rec]);
    expect(useDatasetStore.getState().loading).toBe(false);
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('boom'));
    await useDatasetStore.getState().refresh();
    expect(useDatasetStore.getState().error).toBe('Error: boom');
    expect(useDatasetStore.getState().loading).toBe(false);
  });
});

describe('datasetStore.importRecording', () => {
  it('does nothing without a project or a picked file', async () => {
    await useDatasetStore.getState().importRecording();
    useProjectStore.setState({ current: project });
    pickMock.mockResolvedValue(null);
    await useDatasetStore.getState().importRecording();
    expect(callMock).not.toHaveBeenCalled();
  });

  it('imports then refreshes', async () => {
    useProjectStore.setState({ current: project });
    pickMock.mockResolvedValue('/data/a.fif');
    callMock.mockResolvedValue(undefined).mockResolvedValueOnce(undefined);
    await useDatasetStore.getState().importRecording();
    expect(callMock).toHaveBeenCalledWith('datasets.import_file', {
      project_root: '/tmp/proj',
      source_path: '/data/a.fif',
    });
    // second call is the refresh list_recordings
    expect(callMock).toHaveBeenLastCalledWith('datasets.list_recordings', {
      project_root: '/tmp/proj',
    });
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    pickMock.mockResolvedValue('/data/a.fif');
    callMock.mockRejectedValue(new Error('nope'));
    await useDatasetStore.getState().importRecording();
    expect(useDatasetStore.getState().error).toBe('Error: nope');
  });
});

describe('datasetStore.select', () => {
  it('clears state when selecting null', async () => {
    useDatasetStore.setState({
      selected: rec,
      info,
      preview: { meta, data: new Float32Array(1) },
      previewChannels: ['x'],
    });
    await useDatasetStore.getState().select(null);
    const s = useDatasetStore.getState();
    expect(s.selected).toBeNull();
    expect(s.info).toBeNull();
    expect(s.preview).toBeNull();
    expect(s.previewChannels).toEqual([]);
  });

  it('inspects and defaults preview channels to good + bads', async () => {
    callMock.mockResolvedValue(info);
    await useDatasetStore.getState().select(rec);
    expect(callMock).toHaveBeenCalledWith('datasets.inspect', {
      path: rec.path,
    });
    const s = useDatasetStore.getState();
    expect(s.info).toEqual(info);
    expect(s.previewChannels).toEqual(['Fp1', 'Fp2', 'bad1']);
  });

  it('stores the error on inspect failure', async () => {
    callMock.mockRejectedValue(new Error('bad file'));
    await useDatasetStore.getState().select(rec);
    expect(useDatasetStore.getState().error).toBe('Error: bad file');
    expect(useDatasetStore.getState().loading).toBe(false);
  });
});

describe('datasetStore.togglePreviewChannel', () => {
  it('toggles a channel on and off', () => {
    useDatasetStore.setState({ previewChannels: ['a'] });
    useDatasetStore.getState().togglePreviewChannel('b');
    expect(useDatasetStore.getState().previewChannels).toEqual(['a', 'b']);
    useDatasetStore.getState().togglePreviewChannel('a');
    expect(useDatasetStore.getState().previewChannels).toEqual(['b']);
  });
});

describe('datasetStore.runPreview', () => {
  it('does nothing without a selection', async () => {
    await useDatasetStore.getState().runPreview();
    expect(callMock).not.toHaveBeenCalled();
  });

  it('fetches meta and binary, parses npy', async () => {
    useDatasetStore.setState({ selected: rec, previewChannels: ['Fp1'] });
    callMock.mockResolvedValue(meta);
    binMock.mockResolvedValue(new ArrayBuffer(8));
    await useDatasetStore.getState().runPreview();
    expect(callMock).toHaveBeenCalledWith('datasets.preview', {
      path: rec.path,
      channel_names: ['Fp1'],
      max_samples: 4000,
    });
    expect(binMock).toHaveBeenCalledWith(meta.npy_path);
    expect(parseNpy).toHaveBeenCalled();
    expect(useDatasetStore.getState().preview?.meta).toEqual(meta);
  });

  it('omits channel_names when none selected', async () => {
    useDatasetStore.setState({ selected: rec, previewChannels: [] });
    callMock.mockResolvedValue(meta);
    binMock.mockResolvedValue(new ArrayBuffer(8));
    await useDatasetStore.getState().runPreview();
    expect(callMock).toHaveBeenCalledWith('datasets.preview', {
      path: rec.path,
      channel_names: undefined,
      max_samples: 4000,
    });
  });

  it('stores the error on failure', async () => {
    useDatasetStore.setState({ selected: rec });
    callMock.mockRejectedValue(new Error('preview failed'));
    await useDatasetStore.getState().runPreview();
    expect(useDatasetStore.getState().error).toBe('Error: preview failed');
  });
});
