import { beforeEach, describe, expect, it } from 'vitest';
import { useJobStore } from './jobStore';
import type { Job } from '../types';

const job = (id: string, state: Job['state'] = 'queued'): Job => ({
  id,
  kind: 'experiment',
  label: `job ${id}`,
  state,
  progress: null,
  detail: null,
  started_at: null,
  finished_at: null,
  error: null,
});

beforeEach(() => {
  useJobStore.setState({ jobs: {} });
});

describe('useJobStore', () => {
  it('upserts jobs by id', () => {
    const { upsert } = useJobStore.getState();
    upsert(job('a'));
    upsert(job('b', 'running'));
    expect(Object.keys(useJobStore.getState().jobs)).toEqual(['a', 'b']);
  });

  it('upsert replaces an existing job with the same id', () => {
    const { upsert } = useJobStore.getState();
    upsert(job('a'));
    upsert({ ...job('a'), label: 'renamed' });
    expect(useJobStore.getState().jobs.a.label).toBe('renamed');
    expect(Object.keys(useJobStore.getState().jobs)).toHaveLength(1);
  });

  it('setState updates state and merges patch', () => {
    const { upsert, setState } = useJobStore.getState();
    upsert(job('a'));
    setState('a', 'running', { progress: 0.5, detail: 'epoch 3' });
    const j = useJobStore.getState().jobs.a;
    expect(j.state).toBe('running');
    expect(j.progress).toBe(0.5);
    expect(j.detail).toBe('epoch 3');
  });

  it('setState is a no-op for unknown ids', () => {
    const before = useJobStore.getState().jobs;
    useJobStore.getState().setState('missing', 'failed');
    expect(useJobStore.getState().jobs).toBe(before);
  });

  it('remove deletes a job', () => {
    const { upsert, remove } = useJobStore.getState();
    upsert(job('a'));
    upsert(job('b'));
    remove('a');
    expect(useJobStore.getState().jobs.a).toBeUndefined();
    expect(useJobStore.getState().jobs.b).toBeDefined();
  });

  it('activeJobs returns only in-flight states', () => {
    const { upsert } = useJobStore.getState();
    upsert(job('q', 'queued'));
    upsert(job('i', 'initialising'));
    upsert(job('r', 'running'));
    upsert(job('c', 'cancelling'));
    upsert(job('done', 'completed'));
    upsert(job('fail', 'failed'));
    upsert(job('cancelled', 'cancelled'));
    expect(
      useJobStore
        .getState()
        .activeJobs()
        .map((j) => j.id)
    ).toEqual(['q', 'i', 'r', 'c']);
  });
});
