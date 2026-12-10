import { beforeEach, describe, expect, it, vi } from 'vitest';
import { restartWorker, systemStats, workerHealth } from '../services/backend';
import { useApplicationStore } from './applicationStore';
import type { SystemStats, WorkerHealth } from '../types';

vi.mock('../services/backend', () => ({
  workerHealth: vi.fn(),
  systemStats: vi.fn(),
  restartWorker: vi.fn(),
}));

const healthMock = vi.mocked(workerHealth);
const statsMock = vi.mocked(systemStats);
const restartMock = vi.mocked(restartWorker);

const ready: WorkerHealth = {
  status: 'ready',
  python_version: '3.13.0',
  packages: { numpy: '2.1.0' },
  detail: null,
};

const stats: SystemStats = {
  cpu_percent: 12,
  memory_used_bytes: 1,
  memory_total_bytes: 2,
  gpu: [],
  disk_used_bytes: 3,
  disk_total_bytes: 4,
  uptime_seconds: 5,
};

beforeEach(() => {
  vi.clearAllMocks();
  useApplicationStore.setState({
    health: null,
    stats: null,
    sidebarCollapsed: false,
  });
});

describe('useApplicationStore', () => {
  it('refreshHealth stores the backend health', async () => {
    healthMock.mockResolvedValue(ready);
    await useApplicationStore.getState().refreshHealth();
    expect(useApplicationStore.getState().health).toEqual(ready);
  });

  it('refreshHealth falls back to an error health when unreachable', async () => {
    healthMock.mockRejectedValue(new Error('ipc down'));
    await useApplicationStore.getState().refreshHealth();
    const h = useApplicationStore.getState().health;
    expect(h?.status).toBe('error');
    expect(h?.detail).toBe('Backend unreachable');
  });

  it('refreshStats stores stats', async () => {
    statsMock.mockResolvedValue(stats);
    await useApplicationStore.getState().refreshStats();
    expect(useApplicationStore.getState().stats).toEqual(stats);
  });

  it('refreshStats swallows failures (best-effort)', async () => {
    statsMock.mockRejectedValue(new Error('nope'));
    await useApplicationStore.getState().refreshStats();
    expect(useApplicationStore.getState().stats).toBeNull();
  });

  it('restartWorker restarts then refreshes health', async () => {
    restartMock.mockResolvedValue(undefined);
    healthMock.mockResolvedValue(ready);
    await useApplicationStore.getState().restartWorker();
    expect(restartMock).toHaveBeenCalledOnce();
    expect(healthMock).toHaveBeenCalledOnce();
    expect(useApplicationStore.getState().health?.status).toBe('ready');
  });

  it('toggleSidebar flips and setSidebarCollapsed sets', () => {
    const s = useApplicationStore.getState();
    s.toggleSidebar();
    expect(useApplicationStore.getState().sidebarCollapsed).toBe(true);
    s.toggleSidebar();
    expect(useApplicationStore.getState().sidebarCollapsed).toBe(false);
    s.setSidebarCollapsed(true);
    expect(useApplicationStore.getState().sidebarCollapsed).toBe(true);
  });
});
