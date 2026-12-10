// Minimal browser mock of the Tauri IPC bridge used by @tauri-apps/api.
// Loaded via page.addInitScript before the app bundle executes.
(function () {
  const callbacks = new Map();
  let nextId = 1;
  const listeners = new Map(); // event -> Map(eventId -> handlerCallbackId)

  const state = {
    projects: [],
    engineCalls: {},
    projectDialogPath: null,
    recordingFile: null,
    binaryFile: null
  };

  function defaultEngineResponse(method, params) {
    switch (method) {
      case 'ping':
        return { pong: true };
      case 'health':
        return {
          python_version: '3.13.0',
          implementation: 'CPython',
          executable: '/usr/bin/python3',
          packages: {
            torch: '2.5.0',
            mne: '1.8.0',
            numpy: '2.1.0',
            'universal-brain': '0.1.1'
          }
        };
      case 'models.catalogue':
        return {
          models: [
            {
              id: 'tiny',
              name: 'Universal Brain Tiny',
              family: 'Universal Brain',
              version: '0.1.1',
              architecture: '12L × 192w masked autoencoder',
              parameters_m: 5.3,
              token_dim: 192,
              modalities: ['eeg', 'meg', 'ieeg', 'fnirs', 'fmri'],
              license: 'CC BY-NC 4.0',
              hf_repo: 'facebook/universal-brain-tiny',
              docs_url: 'https://example.com',
              available: true
            }
          ],
          devices: ['eeg', 'meg', 'ieeg', 'fnirs', 'fmri'],
          license_note: 'CC BY-NC 4.0 — non-commercial research use'
        };
      case 'models.status':
        return { models: {} };
      case 'datasets.list_recordings':
        return [];
      case 'datasets.validate':
        return {
          path: params && params.path ? params.path : '',
          valid: true,
          errors: [],
          warnings: [],
          info: {}
        };
      case 'embeddings.list':
        return [];
      case 'experiments.list':
        return [];
      case 'reports.list':
        return [];
      case 'benchmarks.info':
        return {
          devices: ['eeg'],
          all_devices: ['eeg'],
          tasks: [],
          models: [],
          suites: [],
          benchmark_versions: {},
          fm_models: [],
          hardware: {
            cuda_available: false,
            cuda_device_count: 0,
            cuda_names: []
          },
          note: ''
        };
      case 'benchmarks.list':
        return [];
      default:
        return {};
    }
  }

  function engineResponse(method, params) {
    const custom = state.engineCalls[method];
    if (custom !== undefined) {
      return typeof custom === 'function' ? custom(params) : custom;
    }
    return defaultEngineResponse(method, params);
  }

  async function invoke(cmd, args) {
    args = args || {};
    switch (cmd) {
      case 'worker_health':
        return {
          status: 'ready',
          python_version: '3.13.0',
          packages: { torch: '2.5.0', mne: '1.8.0' },
          detail: null
        };
      case 'system_stats':
        return {
          cpu_percent: 12.3,
          memory_used_bytes: 8_000_000_000,
          memory_total_bytes: 16_000_000_000,
          gpu: [],
          disk_used_bytes: 100_000_000_000,
          disk_total_bytes: 500_000_000_000,
          uptime_seconds: 7200
        };
      case 'list_projects':
        return state.projects;
      case 'create_project': {
        const project = {
          id: 'proj-1',
          name: args.name,
          root_path: args.rootPath,
          created_at: new Date().toISOString(),
          modified_at: new Date().toISOString(),
          description: null
        };
        state.projects = [...state.projects, project];
        return project;
      }
      case 'open_project_dialog':
        return state.projectDialogPath;
      case 'worker_start':
      case 'worker_stop':
      case 'worker_restart':
        return null;
      case 'engine_call':
        return engineResponse(args.method, args.params || {});
      case 'read_binary_file':
        return state.binaryFile || new ArrayBuffer(0);
      case 'pick_recording_file':
        return state.recordingFile;
      case 'plugin:event|listen': {
        const handlerId = nextId++;
        callbacks.set(handlerId, args.handler);
        const eventId = nextId++;
        if (!listeners.has(args.event)) listeners.set(args.event, new Map());
        listeners.get(args.event).set(eventId, handlerId);
        return eventId;
      }
      case 'plugin:event|unlisten':
        return null;
      case 'plugin:event|emit':
      case 'plugin:event|emit_to':
        return null;
      default:
        throw new Error(`Unmocked Tauri command: ${cmd}`);
    }
  }

  window.__TAURI_INTERNALS__ = {
    invoke,
    transformCallback: (cb) => {
      const id = nextId++;
      callbacks.set(id, cb);
      return id;
    },
    unregisterCallback: (id) => callbacks.delete(id),
    convertFileSrc: (p) => p
  };
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
    unregisterListener: () => {}
  };

  function makeNpy(shape, data) {
    const [rows, cols] = shape;
    const header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${rows}, ${cols}), }`;
    let headerLen = header.length + 1;
    const pad = (64 - ((10 + headerLen) % 64)) % 64;
    const fullHeader = header + ' '.repeat(pad) + '\n';
    headerLen = fullHeader.length;

    const buffer = new ArrayBuffer(10 + headerLen + rows * cols * 4);
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59], 0);
    view.setUint8(6, 1);
    view.setUint8(7, 0);
    view.setUint16(8, headerLen, true);
    bytes.set(new TextEncoder().encode(fullHeader), 10);
    const f32 = new Float32Array(buffer, 10 + headerLen, rows * cols);
    f32.set(data);
    return buffer;
  }

  window.__UBX_E2E__ = {
    state,
    setProjects: (projects) => {
      state.projects = projects;
    },
    setEngineCall: (method, response) => {
      state.engineCalls[method] = response;
    },
    setProjectDialogPath: (p) => {
      state.projectDialogPath = p;
    },
    setRecordingFile: (p) => {
      state.recordingFile = p;
    },
    setBinaryFile: (buffer) => {
      state.binaryFile = buffer;
    },
    makeNpy,
    emitEvent: (event, payload) => {
      const map = listeners.get(event);
      if (!map) return;
      for (const handlerId of map.values()) {
        const cb = callbacks.get(handlerId);
        if (cb) cb({ event, payload, id: handlerId });
      }
    }
  };
})();
