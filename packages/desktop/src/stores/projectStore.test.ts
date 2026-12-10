import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createProject, listProjects } from '../services/backend';
import { useProjectStore } from './projectStore';
import type { Project } from '../types';

vi.mock('../services/backend', () => ({
  listProjects: vi.fn(),
  createProject: vi.fn(),
}));

const listMock = vi.mocked(listProjects);
const createMock = vi.mocked(createProject);

const project = (id: string): Project => ({
  id,
  name: `project ${id}`,
  root_path: `/tmp/${id}`,
  created_at: '2026-01-01',
  modified_at: '2026-01-01',
  description: null,
});

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
});

describe('useProjectStore', () => {
  it('refresh loads projects and clears loading', async () => {
    const ps = [project('a'), project('b')];
    listMock.mockResolvedValue(ps);
    await useProjectStore.getState().refresh();
    const s = useProjectStore.getState();
    expect(s.projects).toEqual(ps);
    expect(s.loading).toBe(false);
    expect(listMock).toHaveBeenCalledOnce();
  });

  it('refresh clears loading even on failure', async () => {
    listMock.mockRejectedValue(new Error('ipc down'));
    await expect(useProjectStore.getState().refresh()).rejects.toThrow();
    expect(useProjectStore.getState().loading).toBe(false);
  });

  it('create creates, refreshes and selects the project', async () => {
    const p = project('new');
    createMock.mockResolvedValue(p);
    listMock.mockResolvedValue([p]);
    const result = await useProjectStore.getState().create('new', '/tmp/new');
    expect(createMock).toHaveBeenCalledWith('new', '/tmp/new');
    expect(listMock).toHaveBeenCalledOnce();
    expect(result).toEqual(p);
    expect(useProjectStore.getState().current).toEqual(p);
  });

  it('open and close switch the current project', () => {
    const s = useProjectStore.getState();
    s.open(project('x'));
    expect(useProjectStore.getState().current?.id).toBe('x');
    s.close();
    expect(useProjectStore.getState().current).toBeNull();
  });
});
