import { test, expect } from '@playwright/test';
test.beforeEach(async ({ page }) => {
  await page.goto('/');
});
test('browse, save, search and open the linked rulebook', async ({ page }) => {
  await expect(page.locator('.item')).toHaveCount(6);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBeTruthy();
  await page.getByText('Can you be offside from a throw-in?').click();
  await expect(page.locator('.answer')).toContainText('No,');
  await expect(page.locator('blockquote')).toContainText('a corner kick');
  const url = await page.locator('.cite a').first().getAttribute('href');
  expect(url).toMatch(/^\/api\/rulebook.pdf#page=\d+$/);
  expect((await page.request.get(url!)).headers()['content-type']).toContain(
    'application/pdf',
  );
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  if (!(await page.locator('aside').isVisible()))
    await page.getByLabel('Toggle navigation').click();
  await page.locator('nav').getByText('Saved').click();
  await expect(page.locator('.item')).toHaveCount(1);
  await page.keyboard.press('Control+k');
  await expect(page.locator('.item')).toHaveCount(26);
  await page.getByLabel('Search questions').fill('offside');
  await expect(page.locator('.item')).toHaveCount(5);
  await page.getByLabel('Toggle theme').click();
  await expect(page.locator('body')).toHaveClass(/dark/);
});
test('missing key and other editions have distinct outcomes', async ({
  page,
}) => {
  await page
    .getByLabel('Football question')
    .fill('Can I score from a throw-in?');
  await page.getByText('Ask RefBot').click();
  await expect(page.locator('.answer')).toContainText('unavailable');
  await page.getByRole('button', { name: 'Back' }).click();
  await page
    .getByLabel('Football question')
    .fill('What are the current rules?');
  await page.keyboard.press('Enter');
  await expect(page.locator('.answer')).toContainText('2024/25 only');
  await expect(page.getByText('Retry')).toHaveCount(0);
});
test('live answers render separate PDF references', async ({ page }) => {
  await page.route('**/api/ask/stream', (route) =>
    route.fulfill({
      body:
        JSON.stringify({
          type: 'result',
          result: {
            mode: 'live',
            status: 'answered',
            answer: 'A test answer',
            sources: [
              {
                number: 1,
                law: 'Law 11',
                section: 'Offside',
                pages: [99, 100].map((n) => ({
                  physical_page: n,
                  pdf_url: '/api/rulebook.pdf#page=' + n,
                  excerpt: 'Excerpt ' + n,
                })),
              },
            ],
          },
        }) + '\n',
    }),
  );
  await page.getByLabel('Football question').fill('When is a player offside?');
  await page.getByText('Ask RefBot').click();
  await expect(page.locator('.answer')).toHaveText('A test answer');
  await expect(page.locator('.cite a')).toHaveCount(2);
  await expect(page.locator('.cite a').last()).toHaveAttribute(
    'href',
    '/api/rulebook.pdf#page=100',
  );
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.getByText('Back', { exact: true }).click();
  await page.getByText('Ask RefBot').click();
  await expect(page.locator('main button[aria-pressed]')).toHaveAttribute(
    'aria-pressed',
    'true',
  );
});

test('navigation toggle supports desktop collapse and mobile keyboard focus', async ({
  page,
}, info) => {
  const toggle = page.getByLabel('Toggle navigation');
  await toggle.click();
  if (info.project.name === 'desktop') {
    await expect(page.locator('aside')).toBeHidden();
    await toggle.click();
    await expect(page.locator('aside')).toBeVisible();
    return;
  }
  await expect(page.locator('aside .brand')).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.locator('aside .quick')).toBeFocused();
  await expect(page.locator('.shell')).toHaveAttribute('inert', '');
  await page.keyboard.press('Escape');
  await expect(toggle).toBeFocused();
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
});

test('practice scores once, cites the rule and retries only missed calls', async ({
  page,
}) => {
  if (!(await page.locator('aside').isVisible()))
    await page.getByLabel('Toggle navigation').click();
  await page.locator('nav').getByText('Referee practice').click();
  for (const [i, choice] of [0, 0, 2, 1, 2, 0, 1, 0].entries()) {
    await page.locator('.option').nth(choice).click();
    await expect(page.locator('.option').first()).toBeDisabled();
    if (i === 0) {
      await page.locator('summary').click();
      await expect(page.locator('.cite a').first()).toHaveAttribute(
        'href',
        /rulebook.pdf#page=/,
      );
    }
    await page.locator('.practice .primary').click();
  }
  await expect(page.locator('h1')).toHaveText('7 of 8 correct');
  await page.getByText('Retry missed calls (1)').click();
  await page.locator('.option').nth(1).click();
  await page.getByText('See results').click();
  await expect(page.locator('h1')).toHaveText('1 of 1 correct');
});

test('keyboard practice advances focus through each call and results', async ({
  page,
}) => {
  if (!(await page.locator('aside').isVisible()))
    await page.getByLabel('Toggle navigation').press('Enter');
  await page.locator('nav').getByText('Referee practice').press('Enter');
  for (let i = 0; i < 8; i++) {
    await expect(page.locator('h1')).toBeFocused();
    await page.keyboard.press('Tab');
    await page.keyboard.press('Enter');
    await expect(page.locator('.answer')).toBeFocused();
    if (i === 2)
      await expect(page.locator('.answer')).toContainText(
        'directly from a throw-in',
      );
    await page.keyboard.press('Tab');
    await page.keyboard.press('Tab');
    await page.keyboard.press('Enter');
  }
  await expect(page.locator('h1')).toBeFocused();
  await expect(page.locator('h1')).toContainText('of 8 correct');
});
