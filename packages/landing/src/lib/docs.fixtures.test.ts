import { describe, expect, it, vi } from 'vitest';

// Synthetic docs tree exercising the helpers that the real docs/ dir
// doesn't reach: nested README slugs, frontmatter variants, ../ escapes,
// anchors, GitHub alerts, custom heading ids and duplicate headings.
const FILES: Record<string, { dir?: boolean; body?: string }> = {
  'README.md': {
    body: [
      '# Root Doc',
      '',
      '[esc](../outside.md) [up](sub/../a.md#sec) [anchor](#root-doc) [ext](https://x.test/y.md)',
      '',
      '> [!NOTE]',
      '> a note body',
      '',
      '> [!WARNING] inline',
      '> warn body',
      '',
      '## Dup',
      '',
      '## Dup',
      '',
      '## Custom {#my-id}',
      '',
      '<script>var x=1;</script><style>.a{}</style>fish &amp; chips &nbsp; &#39;q&#39;',
    ].join('\n'),
  },
  sub: { dir: true },
  'sub/README.md': {
    body: [
      '---',
      'title: Sub Index',
      'order: 1',
      '---',
      '',
      '# Sub',
      '',
      '[rel](a.md) [dot](./b.md) [up](../b.md)',
    ].join('\n'),
  },
  'sub/a.md': {
    body: '# A\n\n## Alpha\n\ntext',
  },
  'sub/b.md': {
    body: 'plain text only',
  },
};

vi.mock('node:fs', () => {
  const norm = (p: string) => p.replace(/\\/g, '/');
  const key = (p: string) => {
    const n = norm(p);
    const idx = n.indexOf('/docs/');
    if (idx >= 0) return n.slice(idx + '/docs/'.length);
    return n.endsWith('/docs') ? '' : n;
  };
  return {
    readdirSync: (dir: string) => {
      const d = key(dir);
      const prefix = d === '' ? '' : `${d}/`;
      const names = new Set<string>();
      for (const k of Object.keys(FILES)) {
        if (k.startsWith(prefix)) {
          const rest = k.slice(prefix.length);
          if (rest && !rest.includes('/')) names.add(rest);
          else if (rest.includes('/')) names.add(rest.split('/')[0]);
        }
      }
      return [...names];
    },
    statSync: (p: string) => ({
      isDirectory: () => Boolean(FILES[key(p)]?.dir),
    }),
    readFileSync: (p: string) => FILES[key(p)]?.body ?? '',
  };
});

import { getDocPages } from './docs';

describe('getDocPages with a synthetic tree', () => {
  const pages = getDocPages();
  const bySlug = (s: string) => pages.find((p) => p.slug === s)!;

  it('walks nested directories and slugs nested README as its dir', () => {
    expect(pages.map((p) => p.slug).sort()).toEqual([
      '',
      'sub',
      'sub/a',
      'sub/b',
    ]);
    expect(bySlug('sub').title).toBe('Sub Index');
    expect(bySlug('sub/a').title).toBe('A');
    expect(bySlug('sub/b').title).toBe('sub/b.md');
  });

  it('uses frontmatter order and falls back to 999', () => {
    const sub = bySlug('sub');
    const b = bySlug('sub/b');
    // 'sub' has order:1 so it sorts before the order-999 pages
    expect(pages[0].slug).toBe('sub');
    expect(pages.indexOf(b)).toBeGreaterThan(pages.indexOf(sub));
  });

  it('rewrites nested relative links against the nested slug', () => {
    const sub = bySlug('sub');
    expect(sub.html).toContain('href="/docs/sub/a/"');
    expect(sub.html).toContain('href="/docs/sub/b/"');
    expect(sub.html).toContain('href="/docs/b/"');
    expect(sub.html).not.toContain('.md"');
  });

  it('resolves .. escapes to the repo blob URL', () => {
    const root = bySlug('');
    expect(root.html).toContain(
      'https://github.com/hieudoanm/universal.brain.extensions/blob/master/outside'
    );
    expect(root.html).toContain('href="#root-doc"');
    expect(root.html).toContain('https://x.test/y.md');
  });

  it('renders alerts, dedupes heading ids and strips {#custom}', () => {
    const root = bySlug('');
    expect(root.html).toContain('border-l-info');
    expect(root.html).toContain('border-l-warning');
    expect(root.html).toContain('id="dup"');
    expect(root.html).toContain('id="dup-1"');
    // {#custom-id} syntax is stripped; id is slugified from the text
    expect(root.html).toContain('id="custom"');
    expect(root.html).not.toContain('{#my-id}');
  });

  it('strips script/style and decodes entities in search text', () => {
    const root = bySlug('');
    expect(root.text).not.toContain('var x=1');
    expect(root.text).not.toContain('.a{}');
    expect(root.text).toContain("fish & chips 'q'");
  });
});
