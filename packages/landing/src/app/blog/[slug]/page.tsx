import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';

import { categoryBadgeClass, tagBadgeClass } from '../badges';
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
  const related = post.related
    .map((s) => getPost(s))
    .filter((p): p is NonNullable<typeof p> => p !== undefined);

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
      </header>
      <article
        className="prose max-w-none"
        dangerouslySetInnerHTML={{ __html: post.html }}
      />
      {related.length > 0 && (
        <nav
          className="border-base-300 mt-12 border-t pt-6"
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
