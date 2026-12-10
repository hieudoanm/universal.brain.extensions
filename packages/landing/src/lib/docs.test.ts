import { describe, expect, it } from 'vitest';

import { getDocPages } from './docs';

describe('getDocPages', () => {
  const pages = getDocPages();

  it('loads every markdown file in packages/landing/md/docs', () => {
    // README index + 17 docs across 7 sections
    expect(pages.length).toBe(20);
  });

  it('uses "" as the slug for the README overview', () => {
    const overview = pages.find((p) => p.slug === '');
    expect(overview).toBeDefined();
    expect(overview!.title).toContain('Universal Brain Extensions');
  });

  it('slugs nested docs without the .md extension', () => {
    const slugs = pages.map((p) => p.slug);
    expect(slugs).toContain('getting-started/installation');
    expect(slugs).toContain('getting-started/quickstart');
    expect(slugs).toContain('studio');
    expect(slugs).toContain('studio/workflows');
    expect(slugs).toContain('concepts/architecture');
    expect(slugs).toContain('concepts/streaming');
    expect(slugs).toContain('concepts/experiments');
    expect(slugs).toContain('guides/recordings');
    expect(slugs).toContain('guides/engine-protocol');
    expect(slugs).toContain('api-reference/engine-methods');
    expect(slugs).toContain('pipeline');
    expect(slugs).toContain('pipeline/sdk');
    expect(slugs).toContain('pipeline/cli');
    expect(slugs).toContain('adapters');
    expect(slugs).toContain('adapters/lsl');
    expect(slugs).toContain('adapters/openbci');
    expect(slugs).toContain('adapters/brainflow');
    expect(slugs.every((s) => !s.endsWith('.md'))).toBe(true);
  });

  it('groups nested docs under their top-level section', () => {
    const bySlug = new Map(pages.map((p) => [p.slug, p.section]));
    expect(bySlug.get('')).toBe('');
    expect(bySlug.get('getting-started/installation')).toBe('getting-started');
    expect(bySlug.get('getting-started/quickstart')).toBe('getting-started');
    expect(bySlug.get('studio')).toBe('studio');
    expect(bySlug.get('studio/workflows')).toBe('studio');
    expect(bySlug.get('concepts/architecture')).toBe('concepts');
    expect(bySlug.get('concepts/streaming')).toBe('concepts');
    expect(bySlug.get('concepts/experiments')).toBe('concepts');
    expect(bySlug.get('guides/recordings')).toBe('guides');
    expect(bySlug.get('guides/development')).toBe('guides');
    expect(bySlug.get('guides/engine-protocol')).toBe('guides');
    expect(bySlug.get('guides/troubleshooting')).toBe('guides');
    expect(bySlug.get('api-reference/engine-methods')).toBe('api-reference');
    expect(bySlug.get('pipeline')).toBe('pipeline');
    expect(bySlug.get('pipeline/sdk')).toBe('pipeline');
    expect(bySlug.get('pipeline/cli')).toBe('pipeline');
    expect(bySlug.get('adapters')).toBe('adapters');
    expect(bySlug.get('adapters/lsl')).toBe('adapters');
    expect(bySlug.get('adapters/openbci')).toBe('adapters');
    expect(bySlug.get('adapters/brainflow')).toBe('adapters');
  });

  it('honours frontmatter order for sorting', () => {
    expect(pages[0].slug).toBe('getting-started/installation');
    expect(pages[1].slug).toBe('getting-started/quickstart');
    // Studio sorts last — it documents the app built on the other packages
    expect(pages[17].slug).toBe('studio');
    expect(pages[18].slug).toBe('studio/workflows');
    // README has no order frontmatter so it sorts last
    expect(pages[pages.length - 1].slug).toBe('');
  });

  it('renders markdown to html with heading ids and a toc', () => {
    const arch = pages.find((p) => p.slug === 'concepts/architecture')!;
    expect(arch.html).toContain('<h1 id=');
    expect(arch.toc.length).toBeGreaterThan(0);
    expect(arch.toc.every((h) => h.level >= 2)).toBe(true);
    expect(arch.text.length).toBeGreaterThan(100);
  });

  it('rewrites relative .md links to docs routes', () => {
    const readme = pages.find((p) => p.slug === '')!;
    expect(readme.html).toContain('href="/docs/getting-started/installation/"');
    expect(readme.html).not.toContain('href="getting-started/installation.md"');
  });

  it('sorts pages deterministically', () => {
    const again = getDocPages();
    expect(again.map((p) => p.slug)).toEqual(pages.map((p) => p.slug));
  });
});
