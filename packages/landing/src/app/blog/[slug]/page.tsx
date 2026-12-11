import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';

import {
  categoryBadgeClass,
  provenanceBadgeClass,
  provenanceLabel,
  tagBadgeClass,
} from '../badges';
import { getPost, getPosts } from '@/lib/blog';

export const generateStaticParams = () =>
  getPosts().map((p) => ({ slug: p.slug }));

interface BlogPostPageProps {
  params: Promise<{ slug: string }>;
}

export const generateMetadata = async ({
  params,
}: BlogPostPageProps): Promise<Metadata> => {
  const { slug } = await params;
  const post = getPost(slug);
  if (!post) return {};
  return {
    title: post.title,
    description: post.description,
    alternates: { canonical: `/blog/${post.slug}/` },
    openGraph: {
      type: 'article',
      title: post.title,
      description: post.description,
      url: `/blog/${post.slug}/`,
      publishedTime: post.date,
      tags: post.tags,
    },
  };
};

const SITE_URL = 'https://hieudoanm.github.io/universal.brain.extensions/';

const REPO_BLOB =
  'https://github.com/hieudoanm/universal.brain.extensions/blob/master';

const PROVENANCE_SHORT: Record<string, string> = {
  real: 'real',
  synthetic: 'synthetic',
  simulated: 'simulated',
  mixed: 'mixed',
};

const articleJsonLd = (post: {
  slug: string;
  title: string;
  description?: string;
  date?: string;
  tags: string[];
}) => ({
  '@context': 'https://schema.org',
  '@type': 'Article',
  headline: post.title,
  description: post.description,
  datePublished: post.date,
  keywords: post.tags.join(', '),
  image: `${SITE_URL}og.png`,
  mainEntityOfPage: `${SITE_URL}blog/${post.slug}/`,
  author: {
    '@type': 'Organization',
    name: 'Hieu Doan',
    url: 'https://hieudoanm.github.io',
  },
  publisher: {
    '@type': 'Organization',
    name: 'Universal Brain Extensions',
    url: SITE_URL,
  },
});

const BlogPostPage = async ({ params }: BlogPostPageProps) => {
  const { slug } = await params;
  const post = getPost(slug);
  if (!post) notFound();
  const all = getPosts();
  const idx = all.findIndex((p) => p.slug === post.slug);
  const prev = idx > 0 ? all[idx - 1] : undefined;
  const next = idx >= 0 && idx < all.length - 1 ? all[idx + 1] : undefined;
  const related = post.related
    .map((s) => getPost(s))
    .filter((p): p is NonNullable<typeof p> => p !== undefined);
  const notebookUrl = post.notebook
    ? `${REPO_BLOB}/packages/landing/notebooks/blog/${post.notebook}`
    : undefined;

  const tocNav = post.toc.length > 1 && (
    <nav aria-label="On this page">
      <p className="text-base-content/50 text-xs font-semibold tracking-wider uppercase">
        On this page
      </p>
      <ul className="border-base-content/10 mt-2 space-y-1">
        {post.toc.map((h) => (
          <li key={h.id} className={h.level > 2 ? 'pl-4' : ''}>
            <a
              href={`#${h.id}`}
              className="text-base-content/60 hover:text-primary block py-0.5 text-sm transition-colors">
              {h.text}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );

  return (
    <main className="mx-auto w-full max-w-3xl px-5 py-20">
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{
          __html: JSON.stringify(articleJsonLd(post)),
        }}
      />
      <Link
        href="/blog/"
        className="text-primary text-sm no-underline hover:underline">
        ← All studies
      </Link>
      <header className="mt-4 mb-8">
        <div className="flex flex-wrap items-center gap-2">
          {post.category && (
            <span className={categoryBadgeClass(post.category)}>
              {post.category}
            </span>
          )}
          {post.tags.map((t) => (
            <span key={t} className={tagBadgeClass(t)}>
              {t}
            </span>
          ))}
          {(() => {
            const label = provenanceLabel(post);
            return label ? (
              <span
                className={provenanceBadgeClass()}
                title="Data provenance · acquisition · model execution">
                {label}
              </span>
            ) : null;
          })()}
          <span className="text-base-content/40 ml-auto font-mono text-xs">
            {[post.author, post.date, `${post.readingTime} min read`]
              .filter(Boolean)
              .join(' · ')}
          </span>
        </div>
        <h1 className="text-base-content mt-2 mb-0 text-4xl leading-tight">
          {post.title}
        </h1>
        {post.description && (
          <p className="text-base-content/60 mt-3 text-lg">
            {post.description}
          </p>
        )}
        {(notebookUrl || post.dataset?.source) && (
          <div className="border-base-300 mt-4 flex flex-wrap gap-x-4 gap-y-1 border-y py-2 text-sm">
            {notebookUrl && (
              <>
                <a
                  href={notebookUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="text-primary no-underline hover:underline">
                  Notebook on GitHub ↗
                </a>
                <a
                  href={`${notebookUrl}?raw=true`}
                  className="text-primary no-underline hover:underline">
                  Download .ipynb
                </a>
              </>
            )}
            {post.dataset?.source && post.dataset.source !== 'n/a' && (
              <a
                href={post.dataset.source}
                target="_blank"
                rel="noreferrer"
                className="text-primary no-underline hover:underline">
                Dataset: {post.dataset.name ?? 'source'} ↗
              </a>
            )}
          </div>
        )}
      </header>
      {tocNav && (
        <details className="border-base-300 mb-6 rounded-lg border px-4 py-3 lg:hidden">
          <summary className="text-base-content/70 cursor-pointer text-sm font-semibold">
            On this page
          </summary>
          <div className="mt-2">{tocNav}</div>
        </details>
      )}
      <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1fr)_11rem] lg:gap-10">
        <article
          className="prose max-w-none"
          dangerouslySetInnerHTML={{ __html: post.html }}
        />
        {tocNav && (
          <div className="hidden self-start lg:sticky lg:top-0 lg:block lg:max-h-[calc(100dvh-7rem)] lg:overflow-y-auto">
            {tocNav}
          </div>
        )}
      </div>
      {(prev || next) && (
        <nav
          className="border-base-300 mt-12 grid grid-cols-2 gap-4 border-t pt-6"
          aria-label="Article navigation">
          <div>
            {prev && (
              <Link
                href={`/blog/${prev.slug}/`}
                className="group border-base-300 flex items-center gap-2 rounded-lg border px-4 py-2 text-sm no-underline">
                <span aria-hidden="true">←</span>
                <span className="flex flex-col">
                  <span className="text-base-content/50 text-xs">Previous</span>
                  <span className="text-base-content font-medium">
                    {prev.title}
                  </span>
                </span>
              </Link>
            )}
          </div>
          <div className="text-right">
            {next && (
              <Link
                href={`/blog/${next.slug}/`}
                className="group border-base-300 ml-auto flex items-center justify-end gap-2 rounded-lg border px-4 py-2 text-sm no-underline">
                <span className="flex flex-col">
                  <span className="text-base-content/50 text-xs">Next</span>
                  <span className="text-base-content font-medium">
                    {next.title}
                  </span>
                </span>
                <span aria-hidden="true">→</span>
              </Link>
            )}
          </div>
        </nav>
      )}
      {related.length > 0 && (
        <nav
          className="border-base-300 mt-8 border-t pt-6"
          aria-label="Related articles">
          <h2 className="text-base-content mb-3 text-sm font-semibold tracking-wide uppercase">
            Related
          </h2>
          <ul className="m-0 flex list-none flex-col gap-2 p-0">
            {related.map((r) => (
              <li key={r.slug}>
                <Link
                  href={`/blog/${r.slug}/`}
                  className="text-primary no-underline hover:underline">
                  {r.title}
                  {r.dataProvenance && (
                    <span className="text-base-content/40 ml-2 font-mono text-xs">
                      {PROVENANCE_SHORT[r.dataProvenance] ?? r.dataProvenance}
                    </span>
                  )}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
      )}
    </main>
  );
};

export default BlogPostPage;
