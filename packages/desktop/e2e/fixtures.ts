import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { test as base, expect } from '@playwright/test';

const mockSource = readFileSync(
  fileURLToPath(new URL('./tauri-mock.js', import.meta.url)),
  'utf8'
);

export const test = base.extend({
  page: async ({ page }, use) => {
    await page.addInitScript(mockSource);
    await use(page);
  },
});

export { expect };

export async function mockProjects(page: any, projects: any[]) {
  await page.addInitScript((projects) => {
    // @ts-expect-error injected by tauri-mock.js
    window.__UBX_E2E__?.setProjects(projects);
  }, projects);
}

export async function mockEngineCall(page: any, method: string, response: any) {
  await page.addInitScript(
    ({ method, response }) => {
      // @ts-expect-error injected by tauri-mock.js
      window.__UBX_E2E__?.setEngineCall(method, response);
    },
    { method, response }
  );
}

export async function mockProjectDialogPath(page: any, path: string) {
  await page.addInitScript((path) => {
    // @ts-expect-error injected by tauri-mock.js
    window.__UBX_E2E__?.setProjectDialogPath(path);
  }, path);
}

export async function mockRecordingFile(page: any, path: string) {
  await page.addInitScript((path) => {
    // @ts-expect-error injected by tauri-mock.js
    window.__UBX_E2E__?.setRecordingFile(path);
  }, path);
}

export async function mockBinaryFile(
  page: any,
  shape: [number, number],
  data: number[]
) {
  await page.addInitScript(
    ({ shape, data }) => {
      // @ts-expect-error injected by tauri-mock.js
      const buffer = window.__UBX_E2E__?.makeNpy(shape, data);
      // @ts-expect-error injected by tauri-mock.js
      window.__UBX_E2E__?.setBinaryFile(buffer);
    },
    { shape, data }
  );
}
