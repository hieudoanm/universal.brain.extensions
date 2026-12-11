import { describe, expect, it } from 'vitest';

import sitemap from './sitemap';

describe('sitemap', () => {
  const entries = sitemap();
  const urls = entries.map((e) => e.url);

  it('includes the home, downloads and docs index', () => {
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/'
    );
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/downloads/'
    );
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/docs/'
    );
  });

  it('includes every doc page', () => {
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/docs/getting-started/installation/'
    );
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/docs/api-reference/engine-methods/'
    );
    expect(urls.filter((u) => u.includes('/docs/'))).toHaveLength(20);
  });

  it('includes the blog index and every post', () => {
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/blog/'
    );
    expect(urls).toContain(
      'https://hieudoanm.github.io/universal.brain.extensions/blog/eeg-sleep-staging-study/'
    );
    expect(urls.filter((u) => u.includes('/blog/'))).toHaveLength(21);
  });
});
