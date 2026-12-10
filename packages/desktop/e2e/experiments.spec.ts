import { expect, mockEngineCall, mockProjects, test } from './fixtures';

const PROJECT = {
  id: 'p1',
  name: 'Demo Project',
  root_path: '/tmp/demo',
  created_at: new Date().toISOString(),
  modified_at: new Date().toISOString(),
  description: null,
};

const EMBEDDING = {
  path: '/tmp/demo/embeddings/rec__xtiny__eeg_mean.npy',
  name: 'rec__xtiny__eeg_mean.npy',
  shape: [16, 128],
  size_bytes: 8192,
  tokens_path: null,
};

const RECORD = {
  id: 'exp_1',
  created_at: new Date().toISOString(),
  embedding_path: EMBEDDING.path,
  recording: '/tmp/demo/rec.fif',
  label_source: 'events',
  n_windows: 12,
  n_dropped: 4,
  n_labels: 3,
  label_names: ['1', '2', '4'],
  is_classification: true,
  model: 'logistic_regression',
  split: 'block',
  test_size: 0.25,
  seed: 0,
  train_size: 9,
  test_size_actual: 3,
  metrics: { accuracy: 0.333, balanced_accuracy: 0.3, f1_macro: 0.28 },
  cv: null,
  warnings: ['temporal split: test windows are strictly later than train'],
  versions: { sklearn: '1.6.0', numpy: '2.1.0' },
  record_path: '/tmp/demo/experiments/exp_1.json',
};

async function openProjectAndGoToExperiments(page: any) {
  await mockProjects(page, [PROJECT]);
  await mockEngineCall(page, 'datasets.list_recordings', []);
  await mockEngineCall(page, 'embeddings.list', [EMBEDDING]);
  await mockEngineCall(page, 'experiments.list', []);
  await mockEngineCall(page, 'experiments.run', RECORD);
  await page.goto('/');
  await page.getByText('Demo Project').click();
  await page.getByRole('button', { name: 'Experiment Studio' }).click();
  await expect(page).toHaveURL(/\/experiments/);
}

test.describe('experiment studio', () => {
  test('shows empty state without project', async ({ page }) => {
    await page.goto('/experiments');
    await expect(
      page.getByText('Open or create a project from the Overview page first.')
    ).toBeVisible();
  });

  test('runs an experiment and shows metrics', async ({ page }) => {
    await openProjectAndGoToExperiments(page);
    await expect(page.getByLabel('Embedding source')).toHaveValue(
      EMBEDDING.path
    );
    await page.getByRole('button', { name: 'Run experiment' }).click();
    await expect(page.getByText('Result · exp_1')).toBeVisible();
    await expect(page.getByText('accuracy', { exact: true })).toBeVisible();
    await expect(page.getByText(/temporal split/)).toBeVisible();
  });

  test('group split reveals group ids input', async ({ page }) => {
    await openProjectAndGoToExperiments(page);
    await page.getByLabel('Split strategy').selectOption('group');
    await expect(
      page.getByText('Group ids — one per window, comma-separated')
    ).toBeVisible();
  });
});
