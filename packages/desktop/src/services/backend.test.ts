import { beforeEach, describe, expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import {
  createProject,
  engineCall,
  listProjects,
  openProjectDialog,
  readBinaryFile,
  restartWorker,
  startWorker,
  stopWorker,
  subscribeEngineEvents,
  systemStats,
  workerHealth,
} from './backend';
import type { EngineEvent } from '../types';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn() }));

const invokeMock = vi.mocked(invoke);
const listenMock = vi.mocked(listen);

beforeEach(() => {
  invokeMock.mockReset();
  listenMock.mockReset();
});

describe('worker commands', () => {
  it('workerHealth invokes worker_health', async () => {
    invokeMock.mockResolvedValue({ status: 'ready' });
    await workerHealth();
    expect(invokeMock).toHaveBeenCalledWith('worker_health');
  });

  it('start/stop/restart invoke their commands', async () => {
    await startWorker();
    await stopWorker();
    await restartWorker();
    expect(invokeMock).toHaveBeenNthCalledWith(1, 'worker_start');
    expect(invokeMock).toHaveBeenNthCalledWith(2, 'worker_stop');
    expect(invokeMock).toHaveBeenNthCalledWith(3, 'worker_restart');
  });

  it('systemStats invokes system_stats', async () => {
    invokeMock.mockResolvedValue({ cpu_percent: 1 });
    await systemStats();
    expect(invokeMock).toHaveBeenCalledWith('system_stats');
  });
});

describe('project commands', () => {
  it('listProjects invokes list_projects', async () => {
    invokeMock.mockResolvedValue([]);
    await listProjects();
    expect(invokeMock).toHaveBeenCalledWith('list_projects');
  });

  it('createProject passes camelCase args', async () => {
    invokeMock.mockResolvedValue({ id: 'p1' });
    await createProject('demo', '/tmp/demo');
    expect(invokeMock).toHaveBeenCalledWith('create_project', {
      name: 'demo',
      rootPath: '/tmp/demo',
    });
  });

  it('openProjectDialog invokes open_project_dialog', async () => {
    invokeMock.mockResolvedValue(null);
    await openProjectDialog();
    expect(invokeMock).toHaveBeenCalledWith('open_project_dialog');
  });
});

describe('engineCall / readBinaryFile', () => {
  it('engineCall forwards method and params', async () => {
    invokeMock.mockResolvedValue({ ok: true });
    const result = await engineCall<{ ok: boolean }>('datasets.list', {
      project_root: '/x',
    });
    expect(result).toEqual({ ok: true });
    expect(invokeMock).toHaveBeenCalledWith('engine_call', {
      method: 'datasets.list',
      params: { project_root: '/x' },
    });
  });

  it('engineCall defaults params to {}', async () => {
    invokeMock.mockResolvedValue(null);
    await engineCall('health');
    expect(invokeMock).toHaveBeenCalledWith('engine_call', {
      method: 'health',
      params: {},
    });
  });

  it('readBinaryFile invokes read_binary_file', async () => {
    invokeMock.mockResolvedValue(new ArrayBuffer(8));
    await readBinaryFile('/tmp/a.npy');
    expect(invokeMock).toHaveBeenCalledWith('read_binary_file', {
      path: '/tmp/a.npy',
    });
  });
});

describe('subscribeEngineEvents', () => {
  it('forwards engine-event payloads to subscribers', async () => {
    type Handler = (e: { payload: EngineEvent }) => void;
    let tauriHandler: Handler | undefined;
    listenMock.mockImplementation(async (_event, handler) => {
      tauriHandler = handler as Handler;
      return () => {};
    });

    const seen: EngineEvent[] = [];
    const unsub = subscribeEngineEvents((e) => seen.push(e));
    await Promise.resolve(); // let the async listen() resolve

    const event: EngineEvent = { type: 'job.progress', data: { pct: 50 } };
    tauriHandler?.({ payload: event });
    expect(seen).toEqual([event]);

    unsub();
    tauriHandler?.({ payload: { type: 'other', data: null } });
    expect(seen).toHaveLength(1);
  });
});
