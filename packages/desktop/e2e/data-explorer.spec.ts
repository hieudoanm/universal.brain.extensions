import {
  expect,
  mockBinaryFile,
  mockEngineCall,
  mockProjects,
  test,
} from './fixtures';

const PROJECT = {
  id: 'p1',
  name: 'Demo Project',
  root_path: '/tmp/demo',
  created_at: new Date().toISOString(),
  modified_at: new Date().toISOString(),
  description: null,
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

async function openProjectAndGoToData(page: any) {
  await mockProjects(page, [PROJECT]);
  await mockEngineCall(page, 'datasets.list_recordings', [RECORDING]);
  await mockEngineCall(page, 'datasets.inspect', RECORDING_INFO);
  await mockEngineCall(page, 'datasets.preview', PREVIEW_META);
  await page.goto('/');
  await page.getByText('Demo Project').click();
  await page.getByRole('button', { name: 'Data Explorer' }).click();
  await expect(page).toHaveURL(/\/data/);
}

test.describe('data explorer', () => {
  test('shows empty state without project', async ({ page }) => {
    await page.goto('/data');
    await expect(
      page.getByRole('heading', { name: 'Data Explorer' })
    ).toBeVisible();
    await expect(
      page.getByText('Open or create a project from the Overview page first.')
    ).toBeVisible();
  });

  test('lists recordings and inspects selection', async ({ page }) => {
    await openProjectAndGoToData(page);
    await expect(page.getByText('test_raw.fif')).toBeVisible();
    await page.getByText('test_raw.fif').click();
    await expect(page.getByText('100 Hz · 2 channels · 2.0 s')).toBeVisible();
    await expect(page.getByText('EEG001')).toBeVisible();
    await expect(page.getByText('Preview channels')).toBeVisible();
  });

  test('runs preview and renders trace', async ({ page }) => {
    await mockBinaryFile(
      page,
      [2, 100],
      Array.from({ length: 200 }, (_, i) => Math.sin(i / 10))
    );
    await openProjectAndGoToData(page);
    await page.getByText('test_raw.fif').click();
    await page.getByRole('button', { name: 'Preview' }).click();
    // EegTrace renders a Plotly chart; wait for the canvas/svg to appear.
    await expect(page.locator('canvas, svg').first()).toBeVisible({
      timeout: 10_000,
    });
  });
});
