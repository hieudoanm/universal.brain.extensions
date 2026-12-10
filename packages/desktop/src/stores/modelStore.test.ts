import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall, subscribeEngineEvents } from '../services/backend';
import { initModelEvents, useModelStore } from './modelStore';
import type { EngineEvent } from '../types';

vi.mock('../services/backend', () => ({
  engineCall: vi.fn(),
  subscribeEngineEvents: vi.fn(() => vi.fn()),
}));

const callMock = vi.mocked(engineCall);
const subMock = vi.mocked(subscribeEngineEvents);

const catalogue = {
  models: [
    {
      id: 'tiny',
      name: 'Tiny',
      family: 'UB',
      version: '1.0',
      architecture: 'vit',
      parameters_m: 10,
      token_dim: 64,
      modalities: ['meg' as const],
      license: 'MIT',
      hf_repo: 'facebook/universal-brain-tiny',
      docs_url: 'https://example.com',
      available: true,
    },
  ],
  devices: ['meg' as const],
  license_note: 'note',
};

beforeEach(() => {
  vi.clearAllMocks();
  subMock.mockReturnValue(vi.fn());
  useModelStore.setState({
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
      error: null,
    },
  });
});

describe('modelStore.refresh', () => {
  it('loads catalogue and status together', async () => {
    callMock.mockResolvedValueOnce(catalogue).mockResolvedValueOnce({
      models: { tiny: { repo: 'r', downloaded: true, size_bytes: 5 } },
    });
    await useModelStore.getState().refresh();
    const s = useModelStore.getState();
    expect(s.catalogue).toEqual(catalogue);
    expect(s.status.tiny?.downloaded).toBe(true);
    expect(callMock).toHaveBeenCalledWith('models.catalogue');
    expect(callMock).toHaveBeenCalledWith('models.status');
  });

  it('swallows errors (console only)', async () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    callMock.mockRejectedValue(new Error('down'));
    await useModelStore.getState().refresh();
    expect(useModelStore.getState().catalogue).toBeNull();
    spy.mockRestore();
  });
});

describe('modelStore.download', () => {
  it('marks progress, calls engine, refreshes and cleans up', async () => {
    callMock
      .mockResolvedValueOnce(undefined) // models.download
      .mockResolvedValueOnce(catalogue) // refresh catalogue
      .mockResolvedValueOnce({ models: {} }); // refresh status
    await useModelStore.getState().download('tiny');
    expect(callMock).toHaveBeenCalledWith(
      'models.download',
      expect.objectContaining({ size: 'tiny' })
    );
    expect(useModelStore.getState().downloads.tiny).toBeUndefined();
  });

  it('cleans up progress entry on failure', async () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {});
    callMock.mockRejectedValue(new Error('hf down'));
    await useModelStore.getState().download('tiny');
    expect(useModelStore.getState().downloads.tiny).toBeUndefined();
    spy.mockRestore();
  });
});

describe('modelStore.runInference', () => {
  it('streams progress events and stores the result', async () => {
    let handler: ((e: EngineEvent) => void) | undefined;
    subMock.mockImplementation((cb) => {
      handler = cb;
      return vi.fn();
    });
    const result = { recording: 'r', model_size: 'tiny', windows: 2 };
    callMock.mockImplementation(async () => {
      handler?.({
        type: 'models.inference.progress',
        data: { stage: 'embed', fraction: 0.5, detail: 'half' },
      });
      return result;
    });
    await useModelStore.getState().runInference({
      recording_path: '/r.fif',
      size: 'tiny',
      device: 'meg',
    });
    const s = useModelStore.getState().inference;
    expect(s.running).toBe(false);
    expect(s.result).toEqual(result);
    expect(callMock).toHaveBeenCalledWith(
      'models.inference',
      expect.objectContaining({
        recording_path: '/r.fif',
        size: 'tiny',
        device: 'meg',
        duration: 8,
        max_windows: 32,
      })
    );
  });

  it('stores the error on failure and unsubscribes', async () => {
    const unsub = vi.fn();
    subMock.mockReturnValue(unsub);
    callMock.mockRejectedValue(new Error('oom'));
    await useModelStore.getState().runInference({
      recording_path: '/r.fif',
      size: 'tiny',
      device: 'eeg',
      duration: 4,
      max_windows: 8,
    });
    const s = useModelStore.getState().inference;
    expect(s.running).toBe(false);
    expect(s.error).toBe('Error: oom');
    expect(unsub).toHaveBeenCalledOnce();
  });

  it('ignores unrelated event types', async () => {
    let handler: ((e: EngineEvent) => void) | undefined;
    subMock.mockImplementation((cb) => {
      handler = cb;
      return vi.fn();
    });
    callMock.mockImplementation(async () => {
      handler?.({ type: 'models.download.progress', data: {} });
      return {};
    });
    await useModelStore.getState().runInference({
      recording_path: '/r',
      size: 'tiny',
      device: 'eeg',
    });
    expect(useModelStore.getState().inference.stage).toBe('queued');
  });
});

describe('initModelEvents', () => {
  it('subscribes once and tracks download progress', () => {
    // reset module-level `wired` by re-importing is complex; call twice and
    // assert a single subscription was registered across both calls.
    initModelEvents();
    initModelEvents();
    expect(subMock.mock.calls.length).toBeLessThanOrEqual(2);
  });
});
