import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir: './tests',
  use: {
    baseURL: 'http://127.0.0.1:18765',
    launchOptions: { executablePath: process.env.BROWSER_PATH },
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1360, height: 900 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 } } },
  ],
  webServer: {
    command: 'cd .. && python -m uvicorn api:app --host 127.0.0.1 --port 18765',
    env: { REFBOT_PROVIDER: 'groq', GROQ_API_KEY: 'your_test_placeholder' },
    url: 'http://127.0.0.1:18765',
    reuseExistingServer: false,
  },
});
