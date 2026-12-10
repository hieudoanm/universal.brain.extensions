import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../services/backend';
import { useBenchmarkStore } from './benchmarkStore';
import { useProjectStore } from './projectStore';
import type { BenchmarkInfo, BenchmarkRun } from '../types';

vi.mock('../services/backend', () => ({
  engineCall: vi.fn(),
}));

const callMock = vi.mocked(engineCall);

const project = {
  id: 'p1',
  name: 'proj',
  root_path: '/tmp/proj',
  created_at: '2026-01-01',
  modified_at: '2026-01-01',
  description: null,
};

const info: BenchmarkInfo = {
  devices: ['eeg'],
  all_devices: ['eeg', 'meg'],
  tasks: ['age'],
  models: ['universal-brain'],
  suites: ['lite'],
  benchmark_versions: { neuralbench: '1.0' },
  fm_models: [],
  hardware: { cuda_available: false, cuda_device_count: 0, cuda_names: [] },
  note: 'note',
};

const run: BenchmarkRun = {
  id: 'br-1',
  created_at: '2026-01-02T00:00:00Z',
  kind: 'neuralbench',
  device: 'eeg',
  tasks: ['age'],
  models: null,
  datasets: null,
  debug: true,
  n_results: 3,
  results: [],
};

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useBenchmarkStore.setState({
    info: null,
    runs: [],
    running: false,
    error: null,
  });
});

describe('benchmarkStore.refreshInfo', () => {
  it('loads benchmark info', async () => {
    callMock.mockResolvedValue(info);
    await useBenchmarkStore.getState().refreshInfo();
    expect(useBenchmarkStore.getState().info).toEqual(info);
    expect(callMock).toHaveBeenCalledWith('benchmarks.info');
  });

  it('stores the error on failure', async () => {
    callMock.mockRejectedValue(new Error('no nb'));
    await useBenchmarkStore.getState().refreshInfo();
    expect(useBenchmarkStore.getState().error).toBe('Error: no nb');
  });
});

describe('benchmarkStore.refreshRuns', () => {
  it('clears runs without a project', async () => {
    useBenchmarkStore.setState({ runs: [run] });
    await useBenchmarkStore.getState().refreshRuns();
    expect(useBenchmarkStore.getState().runs).toEqual([]);
  });

  it('loads runs for the project', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockResolvedValue([run]);
    await useBenchmarkStore.getState().refreshRuns();
    expect(callMock).toHaveBeenCalledWith('benchmarks.list', {
      project_root: '/tmp/proj',
    });
    expect(useBenchmarkStore.getState().runs).toEqual([run]);
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('nope'));
    await useBenchmarkStore.getState().refreshRuns();
    expect(useBenchmarkStore.getState().error).toBe('Error: nope');
  });
});

describe('benchmarkStore.run', () => {
  it('does nothing without a project', async () => {
    await useBenchmarkStore
      .getState()
      .run({ device: 'eeg', tasks: ['age'], debug: true });
    expect(callMock).not.toHaveBeenCalled();
  });

  it('runs with null models when empty and refreshes runs', async () => {
    useProjectStore.setState({ current: project });
    callMock
      .mockResolvedValueOnce({ id: 'br-2' }) // benchmarks.run
      .mockResolvedValueOnce([run]); // refreshRuns
    await useBenchmarkStore.getState().run({
      device: 'eeg',
      tasks: ['age', 'memory'],
      models: [],
      debug: true,
      download: true,
    });
    expect(callMock).toHaveBeenNthCalledWith(1, 'benchmarks.run', {
      project_root: '/tmp/proj',
      device: 'eeg',
      tasks: ['age', 'memory'],
      models: null,
      debug: true,
      download: true,
    });
    expect(useBenchmarkStore.getState().running).toBe(false);
  });

  it('passes model list through when provided', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockResolvedValueOnce({}).mockResolvedValueOnce([]);
    await useBenchmarkStore.getState().run({
      device: 'meg',
      tasks: ['age'],
      models: ['ub'],
      debug: false,
    });
    expect(callMock).toHaveBeenNthCalledWith(1, 'benchmarks.run', {
      project_root: '/tmp/proj',
      device: 'meg',
      tasks: ['age'],
      models: ['ub'],
      debug: false,
      download: false,
    });
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('cuda missing'));
    await useBenchmarkStore
      .getState()
      .run({ device: 'eeg', tasks: ['age'], debug: true });
    expect(useBenchmarkStore.getState().error).toBe('Error: cuda missing');
    expect(useBenchmarkStore.getState().running).toBe(false);
  });
});
