import { expect, mockEngineCall, mockProjects, test } from './fixtures';

const PROJECT = {
  id: 'p1',
  name: 'Demo Project',
  root_path: '/tmp/demo',
  created_at: new Date().toISOString(),
  modified_at: new Date().toISOString(),
  description: null,
};

async function openProjectAndGoToModels(page: any) {
  await mockProjects(page, [PROJECT]);
  await mockEngineCall(page, 'datasets.list_recordings', []);
  await page.goto('/');
  await page.getByText('Demo Project').click();
  await page.getByRole('button', { name: 'Model Laboratory' }).click();
  await expect(page).toHaveURL(/\/models/);
}

test.describe('model laboratory', () => {
  test('shows empty state without project', async ({ page }) => {
    await page.goto('/models');
    await expect(
      page.getByRole('heading', { name: 'Model Laboratory' })
    ).toBeVisible();
    await expect(
      page.getByText('Open or create a project from the Overview page first.')
    ).toBeVisible();
  });

  test('loads catalogue and shows model cards', async ({ page }) => {
    await openProjectAndGoToModels(page);
    await expect(page.getByText('Universal Brain Tiny')).toBeVisible();
    await expect(page.getByText('CC BY-NC 4.0', { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Selected' })).toBeVisible();
  });
});
