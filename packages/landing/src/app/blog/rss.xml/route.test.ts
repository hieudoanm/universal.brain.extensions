import { describe, expect, it } from 'vitest';

import { getPosts } from '@/lib/blog';

import { GET } from './route';

describe('blog rss route', () => {
  it('returns an RSS 2.0 feed with one item per post', async () => {
    const res = GET();
    expect(res.headers.get('content-type')).toContain('application/rss+xml');
    const xml = await res.text();
    expect(xml).toContain('<rss version="2.0">');
    expect(xml).toContain('<title>Universal Brain Extensions — Blog</title>');
    expect(xml).toContain('/blog/eeg-sleep-staging-study/');
    expect((xml.match(/<item>/g) ?? []).length).toBe(getPosts().length);
  });
});
