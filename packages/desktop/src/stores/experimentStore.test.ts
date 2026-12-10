import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../services/backend';
import { useExperimentStore } from './experimentStore';
import { useProjectStore } from './projectStore';
import type { ExperimentRecord } from '../types';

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

const record: ExperimentRecord = {
  id: 'exp-1',
  created_at: '2026-01-02T00:00:00Z',
  embedding_path: '/e.npy',
  recording: null,
  label_source: 'events',
  n_windows: 10,
  n_dropped: 1,
  n_labels: 2,
  label_names: ['a', 'b'],
  is_classification: true,
  model: 'logistic_regression',
  split: 'block',
  test_size: 0.25,
  seed: 0,
  train_size: 7,
  test_size_actual: 2,
  metrics: { accuracy: 0.9 },
  cv: null,
  warnings: [],
  versions: { sklearn: '1.5' },
};

const params = {
  embedding_path: '/e.npy',
  model: 'logistic_regression',
  split: 'block',
  test_size: 0.25,
  seed: 0,
  label_source: 'events',
  cv_folds: 0,
};

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useExperimentStore.setState({
    experiments: [],
    running: false,
    error: null,
    lastResult: null,
  });
});

describe('experimentStore.refresh', () => {
  it('clears experiments without a project', async () => {
    useExperimentStore.setState({ experiments: [record] });
    await useExperimentStore.getState().refresh();
    expect(useExperimentStore.getState().experiments).toEqual([]);
  });

  it('loads experiments for the project', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockResolvedValue([record]);
    await useExperimentStore.getState().refresh();
    expect(callMock).toHaveBeenCalledWith('experiments.list', {
      project_root: '/tmp/proj',
    });
    expect(useExperimentStore.getState().experiments).toEqual([record]);
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('nope'));
    await useExperimentStore.getState().refresh();
    expect(useExperimentStore.getState().error).toBe('Error: nope');
  });
});

describe('experimentStore.run', () => {
  it('does nothing without a project', async () => {
    await useExperimentStore.getState().run(params);
    expect(callMock).not.toHaveBeenCalled();
  });

  it('runs, stores lastResult and refreshes', async () => {
    useProjectStore.setState({ current: project });
    callMock
      .mockResolvedValueOnce(record) // experiments.run
      .mockResolvedValueOnce([record]); // refresh list
    await useExperimentStore.getState().run(params);
    expect(callMock).toHaveBeenNthCalledWith(1, 'experiments.run', {
      project_root: '/tmp/proj',
      ...params,
    });
    const s = useExperimentStore.getState();
    expect(s.lastResult).toEqual(record);
    expect(s.running).toBe(false);
    expect(s.experiments).toEqual([record]);
  });

  it('stores the error and clears running on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('split failed'));
    await useExperimentStore.getState().run(params);
    const s = useExperimentStore.getState();
    expect(s.error).toBe('Error: split failed');
    expect(s.running).toBe(false);
    expect(s.lastResult).toBeNull();
  });
});

describe('compare', () => {
  beforeEach(() => {
    useProjectStore.setState({ current: project });
    useExperimentStore.setState({
      experiments: [],
      running: false,
      comparing: false,
      error: null,
      lastResult: null,
      compareResult: null,
    });
  });

  it('stores the comparison result', async () => {
    const cmp = {
      a: { id: 'a' },
      b: { id: 'b' },
      metrics: { accuracy: { a: 1, b: 0.5, delta: -0.5 } },
    };
    callMock.mockResolvedValue(cmp as never);
    await useExperimentStore.getState().compare('a', 'b');
    expect(callMock).toHaveBeenCalledWith(
      'experiments.compare',
      expect.objectContaining({
        a: 'a',
        b: 'b',
        project_root: project.root_path,
      })
    );
    expect(useExperimentStore.getState().compareResult).toEqual(cmp);
    expect(useExperimentStore.getState().comparing).toBe(false);
  });

  it('records the error and clears comparing on failure', async () => {
    callMock.mockRejectedValue(new Error('boom'));
    await useExperimentStore.getState().compare('a', 'b');
    expect(useExperimentStore.getState().error).toContain('boom');
    expect(useExperimentStore.getState().comparing).toBe(false);
    expect(useExperimentStore.getState().compareResult).toBeNull();
  });
});
