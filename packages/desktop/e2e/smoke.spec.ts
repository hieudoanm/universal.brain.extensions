import { expect, test } from './fixtures';

test.describe('shell navigation', () => {
  test('loads the app shell with sidebar and status bar', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
    await expect(page.getByText('UNIVERSAL BRAIN')).toBeVisible();
    await expect(page.getByRole('button', { name: 'Overview' })).toBeVisible();
    await expect(
      page.getByRole('button', { name: 'Data Explorer' })
    ).toBeVisible();
    await expect(
      page.getByRole('button', { name: 'Model Laboratory' })
    ).toBeVisible();
  });

  test('navigates between workspaces', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('button', { name: 'Data Explorer' }).click();
    await expect(page).toHaveURL(/\/data/);
    await expect(
      page.getByRole('heading', { name: 'Data Explorer' })
    ).toBeVisible();

    await page.getByRole('button', { name: 'Model Laboratory' }).click();
    await expect(page).toHaveURL(/\/models/);
    await expect(
      page.getByRole('heading', { name: 'Model Laboratory' })
    ).toBeVisible();

    await page.getByRole('button', { name: 'Reports' }).click();
    await expect(page).toHaveURL(/\/reports/);
    await expect(
      page.getByRole('heading', { name: 'Research Reports' })
    ).toBeVisible();
  });

  test('unknown route redirects to overview', async ({ page }) => {
    await page.goto('/does-not-exist');
    await expect(page).toHaveURL(/\/$/);
    await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
  });

  test('command palette navigates via keyboard', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible();
    await page.keyboard.press('Meta+k');
    await expect(page.getByPlaceholder('Type a command…')).toBeVisible();
    await page.keyboard.type('data');
    await page.keyboard.press('Enter');
    await expect(page).toHaveURL(/\/data/);
    await expect(
      page.getByRole('heading', { name: 'Data Explorer' })
    ).toBeVisible();
  });

  test('sidebar collapse toggles width', async ({ page }) => {
    await page.goto('/');
    const sidebar = page.locator('aside');
    await expect(sidebar).toHaveClass(/w-52/);
    await page.getByTitle('Collapse sidebar').click();
    await expect(sidebar).toHaveClass(/w-12/);
    await page.getByTitle('Expand sidebar').click();
    await expect(sidebar).toHaveClass(/w-52/);
  });
});
