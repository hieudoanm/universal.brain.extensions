import { getPosts } from '@/lib/blog';

export const dynamic = 'force-static';

const SITE = 'https://hieudoanm.github.io/universal.brain.extensions';

const esc = (s: string) =>
  s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

export function GET() {
  const items = getPosts()
    .map((p) => {
      const link = `${SITE}/blog/${p.slug}/`;
      const pubDate = p.date ? new Date(p.date).toUTCString() : '';
      return `    <item>
      <title>${esc(p.title)}</title>
      <link>${link}</link>
      <guid isPermaLink="true">${link}</guid>${p.description ? `\n      <description>${esc(p.description)}</description>` : ''}${pubDate ? `\n      <pubDate>${pubDate}</pubDate>` : ''}${p.tags.length ? `\n      <category>${esc(p.tags.join(', '))}</category>` : ''}
    </item>`;
    })
    .join('\n');

  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Universal Brain Extensions — Blog</title>
    <link>${SITE}/blog/</link>
    <description>Example neuroscience studies you can run end-to-end in Universal Brain Studio — one protocol per recording modality.</description>
    <language>en</language>
${items}
  </channel>
</rss>
`;

  return new Response(xml, {
    headers: { 'content-type': 'application/rss+xml; charset=utf-8' },
  });
}
