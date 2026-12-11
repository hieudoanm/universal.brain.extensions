import type { MetadataRoute } from 'next';
import { getPosts } from '@/lib/blog';
import { pageCount } from './blog/PostList';
import { getDocPages } from '@/lib/docs';

export const dynamic = 'force-static';

const SITE_URL = 'https://hieudoanm.github.io/universal.brain.extensions/';

const sitemap = (): MetadataRoute.Sitemap => [
  { url: `${SITE_URL}`, changeFrequency: 'weekly', priority: 1 },
  {
    url: `${SITE_URL}downloads/`,
    changeFrequency: 'monthly',
    priority: 0.7,
  },
  {
    url: `${SITE_URL}docs/`,
    changeFrequency: 'monthly',
    priority: 0.6,
  },
  {
    url: `${SITE_URL}blog/`,
    changeFrequency: 'weekly',
    priority: 0.6,
  },
  ...Array.from(
    { length: pageCount(getPosts().length) - 1 },
    (_, i) => i + 2
  ).map((n) => ({
    url: `${SITE_URL}blog/page/${n}/`,
    changeFrequency: 'weekly' as const,
    priority: 0.5,
  })),
  ...getPosts().map((p) => ({
    url: `${SITE_URL}blog/${p.slug}/`,
    lastModified: p.date,
    changeFrequency: 'monthly' as const,
    priority: 0.5,
  })),
  ...getDocPages()
    .filter((p) => p.slug !== '')
    .map((p) => ({
      url: `${SITE_URL}docs/${p.slug}/`,
      changeFrequency: 'monthly' as const,
      priority: 0.5,
    })),
];

export default sitemap;
