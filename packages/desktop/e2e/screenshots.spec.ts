import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import {
  expect,
  mockBinaryFile,
  mockEngineCall,
  mockProjects,
  test,
} from './fixtures';

// Visual snapshots of every workspace with populated mock data. Runs as part
// of `pnpm e2e`; CI uploads packages/desktop/screenshots/ as an artifact.

const SHOTS = fileURLToPath(new URL('../screenshots', import.meta.url));
mkdirSync(SHOTS, { recursive: true });

test.use({ viewport: { width: 1600, height: 1000 } });
test.describe.configure({ mode: 'serial' });

const PROJECT = {
  id: 'p1',
  name: 'Demo Project',
  root_path: '/tmp/demo',
  created_at: new Date().toISOString(),
  modified_at: new Date().toISOString(),
  description: null,
};

const PROJECT2 = {
  ...PROJECT,
  id: 'p2',
  name: 'Sleep Study 2026',
  root_path: '/tmp/sleep',
};

const RECORDING = {
  path: '/tmp/demo/recordings/test_raw.fif',
  name: 'test_raw.fif',
  size_bytes: 1_000_000,
  format: 'fif',
  relative: 'recordings/test_raw.fif',
};

const RECORDING_INFO = {
  path: RECORDING.path,
  name: RECORDING.name,
  format: 'fif',
  sfreq: 100,
  n_times: 200,
  duration_s: 2,
  n_channels: 2,
  channel_names: ['EEG001', 'EEG002'],
  channel_types: { eeg: 2 },
  bads: [],
  meas_date: '2026-01-01',
  description: '',
  highpass: 0,
  lowpass: 100,
  size_bytes: RECORDING.size_bytes,
};

const PREVIEW_META = {
  npy_path: '/tmp/preview.npy',
  shape: [2, 100] as [number, number],
  sfreq: 100,
  original_sfreq: 100,
  decimation: 1,
  t_start: 0,
  duration_s: 1,
  channel_names: ['EEG001', 'EEG002'],
  bads: [],
  units: 'eeg',
};

// Deterministic procedurally-generated sensor layout: ~59 EEG electrodes on
// a scalp cap, 16 MEG sensors on a helmet ring, plus stim/EOG/ECG channels.
// Head coords (MNE): +x left, +y front, +z up, metres.
const EEG_NAMES = [
  'Fp1',
  'Fpz',
  'Fp2',
  'AF7',
  'AF3',
  'AFz',
  'AF4',
  'AF8',
  'F7',
  'F5',
  'F3',
  'F1',
  'Fz',
  'F2',
  'F4',
  'F6',
  'F8',
  'FT7',
  'FC5',
  'FC3',
  'FC1',
  'FCz',
  'FC2',
  'FC4',
  'FC6',
  'FT8',
  'T7',
  'C5',
  'C3',
  'C1',
  'Cz',
  'C2',
  'C4',
  'C6',
  'T8',
  'TP7',
  'CP5',
  'CP3',
  'CP1',
  'CPz',
  'CP2',
  'CP4',
  'CP6',
  'TP8',
  'P7',
  'P5',
  'P3',
  'P1',
  'Pz',
  'P2',
  'P4',
  'P6',
  'P8',
  'PO7',
  'PO3',
  'POz',
  'PO4',
  'PO8',
  'O1',
  'Oz',
  'O2',
];

const BAD_EEG = new Set(['Fp2', 'C4', 'P8']);

function scalpPosition(i: number, n: number): [number, number, number] {
  // Fibonacci sphere on the upper ~2/3 of a head ellipsoid (cap radius ~9.5 cm)
  const phi = Math.acos(1 - (2 * (i + 0.5)) / n); // polar angle from +z
  const theta = Math.PI * (1 + Math.sqrt(5)) * i; // golden angle
  const cap = phi < Math.PI * 0.62; // keep upper hemisphere-ish
  const r = cap ? 1 : 0.82; // lower rows sit slightly inside (neck/jaw)
  const x = 0.095 * r * Math.sin(phi) * Math.cos(theta);
  const y = 0.105 * r * Math.sin(phi) * Math.sin(theta) + 0.005;
  const z = 0.115 * r * Math.cos(phi) + 0.01;
  return [x, y, Math.max(z, 0.015)];
}

function megPosition(i: number): [number, number, number] {
  // Helmet ring: azimuth around the head at two heights
  const az = (i / 16) * Math.PI * 2;
  const z = 0.045 + (i % 2) * 0.045;
  const rad = 0.125 - (i % 2) * 0.008;
  return [rad * Math.cos(az), rad * Math.sin(az) * 0.9 - 0.01, z];
}

const SENSOR_CHANNELS = [
  ...EEG_NAMES.map((name, i) => ({
    name,
    kind: 2, // EEG
    coil_type: 0,
    position: scalpPosition(i, EEG_NAMES.length) as number[] | null,
    bad: BAD_EEG.has(name),
  })),
  ...Array.from({ length: 16 }, (_, i) => ({
    name: `MEG${String(i + 1).padStart(3, '0')}`,
    kind: 1, // MEG
    coil_type: i % 2, // mix of magnetometer/gradiometer
    position: megPosition(i) as number[],
    bad: i === 7,
  })),
  {
    name: 'EOG061',
    kind: 4,
    coil_type: 0,
    position: [0.07, 0.09, 0.03],
    bad: false,
  },
  { name: 'ECG063', kind: 5, coil_type: 0, position: null, bad: false },
  { name: 'STI014', kind: 3, coil_type: 0, position: null, bad: false },
];

const SENSOR_DATA = {
  path: RECORDING.path,
  coordinate_frame: 'head',
  unit: 'm',
  n_channels: SENSOR_CHANNELS.length,
  n_with_position: SENSOR_CHANNELS.filter((c) => c.position).length,
  channels: SENSOR_CHANNELS,
};

// Procedural "cortex": two translucent half-ellipsoid shells (inflated
// fsaverage style) built from a lat/long grid, split at the midline.
function ellipsoidHemisphere(sign: 1 | -1): {
  vertices: number[][];
  faces: number[][];
} {
  const stacks = 22;
  const slices = 44;
  const cx = 0.018 * sign; // hemispheres offset slightly off midline
  const rx = 0.062;
  const ry = 0.088;
  const rz = 0.105;
  const cy = -0.012;
  const cz = 0.035;
  const vertices: number[][] = [];
  const faces: number[][] = [];
  const idx = (lat: number, lon: number) => lat * (slices + 1) + lon;

  for (let lat = 0; lat <= stacks; lat++) {
    // polar angle from +z (top) down past the equator to the bottom
    const phi = (lat / stacks) * Math.PI * 0.94;
    for (let lon = 0; lon <= slices; lon++) {
      const theta = (lon / slices) * Math.PI * 2 - Math.PI / 2;
      const x = cx + rx * Math.sin(phi) * Math.cos(theta);
      const y = cy + ry * Math.sin(phi) * Math.sin(theta);
      const z = cz + rz * Math.cos(phi);
      vertices.push([x, y, z]);
    }
  }
  const centroidX = (f: number[]) =>
    (vertices[f[0]][0] + vertices[f[1]][0] + vertices[f[2]][0]) / 3;
  for (let lat = 0; lat < stacks; lat++) {
    for (let lon = 0; lon < slices; lon++) {
      const a = idx(lat, lon);
      const b = idx(lat + 1, lon);
      const c = idx(lat + 1, lon + 1);
      const d = idx(lat, lon + 1);
      for (const f of [
        [a, b, c],
        [a, c, d],
      ]) {
        // +x is the left side in head coords — keep each face on its side
        if (Math.sign(centroidX(f)) === sign) faces.push(f);
      }
    }
  }
  return { vertices, faces };
}

const SURFACE_DATA = {
  mesh: 'fsaverage5',
  coordinate_frame: 'head',
  unit: 'm',
  surfaces: {
    infl_left: ellipsoidHemisphere(1), // +x = left in head coords
    infl_right: ellipsoidHemisphere(-1),
  },
};

const EMBEDDING = {
  path: '/tmp/demo/embeddings/rec__xtiny__eeg_mean.npy',
  name: 'rec__xtiny__eeg_mean.npy',
  shape: [16, 128],
  size_bytes: 8192,
  tokens_path: null,
};

const EXPERIMENT = {
  id: 'exp_1',
  created_at: new Date().toISOString(),
  embedding_path: EMBEDDING.path,
  recording: '/tmp/demo/rec.fif',
  label_source: 'events',
  n_windows: 120,
  n_dropped: 8,
  n_labels: 4,
  label_names: ['W', 'N1', 'N2', 'REM'],
  is_classification: true,
  model: 'logistic_regression',
  split: 'block',
  test_size: 0.25,
  seed: 0,
  train_size: 90,
  test_size_actual: 30,
  metrics: {
    accuracy: 0.78,
    balanced_accuracy: 0.74,
    f1_macro: 0.71,
    cohen_kappa: 0.62,
  },
  cv: null,
  warnings: ['temporal split: test windows are strictly later than train'],
  versions: { sklearn: '1.6.0', numpy: '2.1.0' },
  record_path: '/tmp/demo/experiments/exp_1.json',
};

const REPORT = {
  path: '/tmp/demo/reports/exp-1.md',
  name: 'exp-1.md',
  size_bytes: 4096,
};

// Deterministic two-cluster point cloud for the analytics scatter.
const PCA_COORDS = Array.from({ length: 80 }, (_, i) => {
  const c = i % 2;
  const a = (i * 2.399963) % (Math.PI * 2); // golden angle spiral
  const r = 0.15 + ((i * 7) % 10) / 40;
  return [
    Math.cos(a) * r + c * 1.4,
    Math.sin(a) * r * 0.6 - c * 0.4,
    Math.sin(a * 2) * 0.2 + c * 0.1,
  ];
});

const PCA_RESULT = {
  source: EMBEDDING.path,
  input_shape: [16, 128],
  n_components: 3,
  coords: PCA_COORDS,
  explained_variance_ratio: [0.42, 0.21, 0.11],
  cum_explained_variance: 0.74,
};

async function snap(page: any, name: string) {
  // Let Plotly/WebGL paint before capturing.
  await page.waitForTimeout(800);
  await page.screenshot({ path: join(SHOTS, `${name}.png`) });
}

async function openProject(page: any, workspace: string) {
  await page.goto('/');
  await page.getByText('Demo Project').click();
  await page.getByRole('button', { name: workspace }).click();
}

test.describe('workspace screenshots', () => {
  test('overview', async ({ page }) => {
    await mockProjects(page, [PROJECT, PROJECT2]);
    await page.goto('/');
    await expect(page.getByText('Demo Project')).toBeVisible();
    await expect(page.getByText('Sleep Study 2026')).toBeVisible();
    await expect(page.getByText('ready', { exact: true })).toBeVisible();
    await snap(page, '01-overview');
  });

  test('data explorer with eeg preview', async ({ page }) => {
    await mockBinaryFile(
      page,
      [2, 100],
      Array.from({ length: 200 }, (_, i) => Math.sin(i / 10))
    );
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', [RECORDING]);
    await mockEngineCall(page, 'datasets.inspect', RECORDING_INFO);
    await mockEngineCall(page, 'datasets.preview', PREVIEW_META);
    await openProject(page, 'Data Explorer');
    await expect(page).toHaveURL(/\/data/);
    await page.getByText('test_raw.fif').click();
    await page.getByRole('button', { name: 'Preview' }).click();
    await expect(page.locator('canvas, svg').first()).toBeVisible({
      timeout: 10_000,
    });
    await snap(page, '02-data-explorer');
  });

  test('brain explorer', async ({ page }) => {
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', [RECORDING]);
    await mockEngineCall(page, 'brain.sensors', SENSOR_DATA);
    await mockEngineCall(page, 'brain.surfaces', SURFACE_DATA);
    await openProject(page, 'Brain Explorer');
    await expect(page).toHaveURL(/\/brain/);
    await expect(page.getByText(/sensors with position/)).toBeVisible({
      timeout: 15_000,
    });
    // Enable the cortical surface layer (mock resolves instantly; snap()
    // waits 800 ms for the meshes to paint).
    await page.getByLabel(/Cortex/).check();
    await snap(page, '03-brain-explorer');
  });

  test('model laboratory', async ({ page }) => {
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', [RECORDING]);
    await mockEngineCall(page, 'models.status', {
      models: {
        tiny: {
          repo: 'facebook/universal-brain-tiny',
          downloaded: true,
          size_bytes: 1_073_741_824,
        },
      },
    });
    await openProject(page, 'Model Laboratory');
    await expect(page).toHaveURL(/\/models/);
    await expect(page.getByText('Universal Brain Tiny')).toBeVisible();
    await expect(page.getByText(/downloaded ·/)).toBeVisible();
    await snap(page, '04-models');
  });

  test('experiment studio', async ({ page }) => {
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', []);
    await mockEngineCall(page, 'embeddings.list', [EMBEDDING]);
    await mockEngineCall(page, 'experiments.list', [EXPERIMENT]);
    await mockEngineCall(page, 'experiments.run', EXPERIMENT);
    await openProject(page, 'Experiment Studio');
    await expect(page).toHaveURL(/\/experiments/);
    await page.getByRole('button', { name: 'Run experiment' }).click();
    await expect(page.getByText('Result · exp_1')).toBeVisible();
    await snap(page, '05-experiments');
  });

  test('visual analytics', async ({ page }) => {
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', []);
    await mockEngineCall(page, 'embeddings.list', [EMBEDDING]);
    await mockEngineCall(page, 'analytics.pca', PCA_RESULT);
    await openProject(page, 'Visual Analytics');
    await expect(page).toHaveURL(/\/analytics/);
    await expect(page.locator('canvas, svg').first()).toBeVisible({
      timeout: 15_000,
    });
    await snap(page, '06-analytics');
  });

  test('research reports', async ({ page }) => {
    await mockProjects(page, [PROJECT]);
    await mockEngineCall(page, 'datasets.list_recordings', []);
    await mockEngineCall(page, 'experiments.list', [EXPERIMENT]);
    await mockEngineCall(page, 'reports.list', [REPORT]);
    await openProject(page, 'Research Reports');
    await expect(page).toHaveURL(/\/reports/);
    await expect(page.getByText('exp-1.md')).toBeVisible();
    await snap(page, '07-reports');
  });
});
