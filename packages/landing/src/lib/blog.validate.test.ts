import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';

import { describe, expect, it } from 'vitest';

import { getPosts } from './blog';

const LANDING = process.cwd();
const NOTEBOOK_DIR = path.join(LANDING, 'notebooks', 'blog');

const DATA_PROVENANCE = ['real', 'synthetic', 'simulated', 'mixed', 'none'];
const ACQUISITION = ['recorded', 'simulated', 'file-based', 'unknown'];
const MODEL_EXECUTION = ['actual', 'mock', 'simulated', 'none'];
const SCIENTIFIC_STATUS = [
  'demonstration',
  'exploratory',
  'validated',
  'methodological',
];

describe('blog metadata validation', () => {
  const posts = getPosts();

  it('has unique slugs', () => {
    const slugs = posts.map((p) => p.slug);
    expect(new Set(slugs).size).toBe(slugs.length);
  });

  it('every post has title, description and date', () => {
    for (const p of posts) {
      expect(p.title, p.slug).toBeTruthy();
      expect(p.description, p.slug).toBeTruthy();
      expect(p.date, p.slug).toBeTruthy();
    }
  });

  it('study posts (methods/modalities) declare a notebook', () => {
    for (const p of posts) {
      if (p.category === 'platform') continue;
      expect(p.notebook, p.slug).toBeTruthy();
    }
  });

  it('provenance fields use allowed values', () => {
    for (const p of posts) {
      if (p.dataProvenance)
        expect(DATA_PROVENANCE, p.slug).toContain(p.dataProvenance);
      if (p.acquisition) expect(ACQUISITION, p.slug).toContain(p.acquisition);
      if (p.modelExecution)
        expect(MODEL_EXECUTION, p.slug).toContain(p.modelExecution);
      if (p.scientificStatus)
        expect(SCIENTIFIC_STATUS, p.slug).toContain(p.scientificStatus);
    }
  });

  it('real-data posts declare dataset name, source and licence', () => {
    for (const p of posts) {
      if (p.dataProvenance !== 'real' && p.dataProvenance !== 'mixed') continue;
      expect(p.dataset?.name, p.slug).toBeTruthy();
      expect(p.dataset?.source, p.slug).toBeTruthy();
      expect(p.dataset?.licence, p.slug).toBeTruthy();
    }
  });

  it('notebook paths resolve to real .ipynb files', () => {
    for (const p of posts) {
      if (!p.notebook) continue;
      const full = path.join(NOTEBOOK_DIR, p.notebook);
      expect(existsSync(full), `${p.slug} → ${p.notebook}`).toBe(true);
    }
  });

  it('local image references resolve to files in public/', () => {
    for (const p of posts) {
      for (const m of p.html.matchAll(
        /src="(\/universal\.brain\.extensions)?(\/images\/[^"]+)"/g
      )) {
        const rel = m[2];
        expect(
          existsSync(path.join(LANDING, 'public', rel)),
          `${p.slug} image ${rel}`
        ).toBe(true);
      }
    }
  });

  it('relatedArticles resolve to published posts', () => {
    const slugs = new Set(posts.map((p) => p.slug));
    for (const p of posts) {
      for (const r of p.related) {
        expect(slugs.has(r), `${p.slug} → ${r}`).toBe(true);
      }
    }
  });
});

describe('notebook structure validation', () => {
  const posts = getPosts().filter((p) => p.notebook);

  it('every referenced notebook is valid JSON with cells', () => {
    for (const p of posts) {
      const full = path.join(NOTEBOOK_DIR, p.notebook!);
      const nb = JSON.parse(readFileSync(full, 'utf8'));
      expect(Array.isArray(nb.cells), p.slug).toBe(true);
      expect(nb.cells.length, p.slug).toBeGreaterThan(0);
      for (const c of nb.cells) {
        expect(['code', 'markdown', 'raw'], p.slug).toContain(c.cell_type);
      }
    }
  });
});
