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

const SENSOR_DATA = {
  path: RECORDING.path,
  coordinate_frame: 'head',
  unit: 'm',
  n_channels: 3,
  n_with_position: 2,
  channels: [
    {
      name: 'MEG0111',
      kind: 1,
      coil_type: 0,
      position: [0.1, 0.0, 0.05],
      bad: false,
    },
    {
      name: 'EEG001',
      kind: 2,
      coil_type: 0,
      position: [0.0, 0.1, 0.1],
      bad: true,
    },
    { name: 'STI014', kind: 3, coil_type: 0, position: null, bad: false },
  ],
};

const SURFACE_DATA = {
  mesh: 'fsaverage5',
  coordinate_frame: 'head',
  unit: 'm',
  surfaces: {
    infl_left: {
      vertices: [
        [0, 0, 0],
        [0.1, 0, 0],
        [0, 0.1, 0],
      ],
      faces: [[0, 1, 2]],
    },
    infl_right: {
      vertices: [
        [0, 0, 0.05],
        [0.1, 0, 0.05],
        [0, 0.1, 0.05],
      ],
      faces: [[0, 1, 2]],
    },
    pial_left: {
      vertices: [
        [0, 0, 0.01],
        [0.1, 0, 0.01],
        [0, 0.1, 0.01],
      ],
      faces: [[0, 1, 2]],
    },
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
