import { expect, test } from '@playwright/test';

test('compare sends independent requests and displays one ruling per edition', async ({
  page,
}) => {
  await page.route('**/api/ask/stream', async (route) => {
    const request = route.request().postDataJSON();
    expect(request.question).toBe('How long can the keeper hold the ball?');
    const newer = request.edition === '2025/26';
    const edition = newer ? 'IFAB 2025/26' : 'IFAB 2024/25';
    await route.fulfill({
      body:
        JSON.stringify({
          type: 'result',
          result: {
            edition,
            status: 'answered',
            answer: newer ? 'Eight seconds' : 'Six seconds',
            sources: [],
          },
        }) + '\n',
    });
  });
  await page.goto('/');
  const nav = page.locator('nav');
  if (!(await nav.isVisible()))
    await page.getByLabel('Toggle navigation').click();
  await nav.getByText('Compare editions').click();
  await page
    .getByLabel('Compare your own question')
    .fill('How long can the keeper hold the ball?');
  await page.getByRole('button', { name: 'Compare rulings' }).click();
  const columns = page.locator('.comparison-grid section');
  await expect(columns.nth(0)).toContainText('IFAB 2024/25');
  await expect(columns.nth(0)).toContainText('Six seconds');
  await expect(columns.nth(1)).toContainText('IFAB 2025/26');
  await expect(columns.nth(1)).toContainText('Eight seconds');
});
