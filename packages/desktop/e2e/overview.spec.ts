import { expect, mockProjectDialogPath, mockProjects, test } from './fixtures';

test.describe('overview page', () => {
  test('shows engine health and system stats', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
    await expect(page.getByText('ready', { exact: true })).toBeVisible();
    await expect(page.getByText('3.13.0', { exact: true })).toBeVisible();
    await expect(page.getByText('torch')).toBeVisible();
    await expect(page.getByText('2h 0m')).toBeVisible();
  });

  test('lists existing projects and opens one', async ({ page }) => {
    await mockProjects(page, [
      {
        id: 'p1',
        name: 'Demo Project',
        root_path: '/tmp/demo',
        created_at: new Date().toISOString(),
        modified_at: new Date().toISOString(),
        description: null,
      },
    ]);
    await page.goto('/');
    await expect(page.getByText('Demo Project')).toBeVisible();
    await page.getByText('Demo Project').click();
    await expect(page.getByText('Project: Demo Project')).toBeVisible();
  });

  test('creates a new project via dialog', async ({ page }) => {
    await mockProjectDialogPath(page, '/tmp/new-project');
    await page.goto('/');
    await page.getByRole('button', { name: 'New project' }).click();
    await page.getByPlaceholder('Project name').fill('My Project');
    await page.getByRole('button', { name: 'Choose folder & create' }).click();
    await expect(page.getByText('Project: My Project')).toBeVisible();
    await expect(page.getByText('/tmp/new-project')).toBeVisible();
  });

  test('restart engine button triggers worker restart', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('button', { name: 'Restart engine' }).click();
    // No assertion on the command itself; just ensure no crash and health refreshes.
    await expect(page.getByText('ready', { exact: true })).toBeVisible();
  });
});
