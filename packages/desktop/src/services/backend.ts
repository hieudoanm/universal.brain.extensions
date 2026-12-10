import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import type { EngineEvent, Project, SystemStats, WorkerHealth } from '../types';

// Thin typed wrappers over Tauri commands. All heavy work happens in Rust/Python.

export function workerHealth(): Promise<WorkerHealth> {
  return invoke('worker_health');
}

export function startWorker(): Promise<void> {
  return invoke('worker_start');
}

export function stopWorker(): Promise<void> {
  return invoke('worker_stop');
}

export function restartWorker(): Promise<void> {
  return invoke('worker_restart');
}

export function systemStats(): Promise<SystemStats> {
  return invoke('system_stats');
}

export function listProjects(): Promise<Project[]> {
  return invoke('list_projects');
}

export function createProject(
  name: string,
  rootPath: string
): Promise<Project> {
  return invoke('create_project', { name, rootPath });
}

export function openProjectDialog(): Promise<string | null> {
  return invoke('open_project_dialog');
}

/** Generic JSON-RPC call into the Python engine. */
export function engineCall<T>(
  method: string,
  params: unknown = {}
): Promise<T> {
  return invoke('engine_call', { method, params });
}

/** Read an engine-produced binary file (npy) as an ArrayBuffer. */
export function readBinaryFile(path: string): Promise<ArrayBuffer> {
  return invoke('read_binary_file', { path });
}

export function pickRecordingFile(): Promise<string | null> {
  return invoke('pick_recording_file');
}

const engineHandlers = new Set<(event: EngineEvent) => void>();
let engineListening = false;

/** Subscribe to engine events. Returns an unsubscribe function. */
export function subscribeEngineEvents(
  handler: (event: EngineEvent) => void
): () => void {
  engineHandlers.add(handler);
  if (!engineListening) {
    engineListening = true;
    void listen<EngineEvent>('engine-event', (e) => {
      for (const h of engineHandlers) h(e.payload);
    });
  }
  return () => {
    engineHandlers.delete(handler);
  };
}
