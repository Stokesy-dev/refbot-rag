import { test, expect } from '@playwright/test';
test('a follow-up uses prior questions only and Back restores the previous ruling', async ({
  page,
}) => {
  const requests: unknown[] = [];
  await page.route('**/api/ask/stream', (route) => {
    requests.push(route.request().postDataJSON());
    return route.fulfill({
      body:
        JSON.stringify({
          type: 'result',
          result: { status: 'answered', answer: 'Fresh ruling', sources: [] },
        }) + '\n',
    });
  });
  await page.goto('/');
  await page.getByText('Can you be offside from a throw-in?').click();
  const first = await page.locator('h1').innerText();
  for (const question of [
    'And from a corner?',
    'What about a free kick?',
    'Why?',
  ]) {
    await page.getByLabel('Follow-up question').fill(question);
    await page.getByText('Ask RefBot').click();
    await expect(page.locator('h1')).toHaveText(question);
  }
  expect(requests).toEqual([
    { question: 'And from a corner?', history: [first] },
    {
      question: 'What about a free kick?',
      history: [first, 'And from a corner?'],
    },
    { question: 'Why?', history: [first, 'What about a free kick?'] },
  ]);
  await page.getByRole('button', { name: 'Save', exact: true }).click();
  await page.getByText('Back', { exact: true }).click();
  await expect(page.locator('h1')).toHaveText('What about a free kick?');
  await page.getByText('Browse examples').click();
  await page.locator('.item').first().click();
  await expect(
    page.getByText('Earlier questions', { exact: true }),
  ).toHaveCount(0);
  const nextRoot = await page.locator('h1').innerText();
  await page.getByLabel('Follow-up question').fill('Why?');
  await page.getByText('Ask RefBot').click();
  await expect(page.locator('h1')).toHaveText('Why?');
  expect(requests.at(-1)).toEqual({ question: 'Why?', history: [nextRoot] });

  for (const name of ['Saved', 'Recent']) {
    if (!(await page.locator('aside').isVisible()))
      await page.getByLabel('Toggle navigation').click();
    await page.locator('nav').getByText(name).click();
    await page.getByLabel('Search questions').fill('offside free kick');
    const card = page.locator('.item').filter({ hasText: 'Why?' });
    await expect(card).toHaveCount(1);
    await expect(card).toContainText('What about a free kick?');
  }
});
