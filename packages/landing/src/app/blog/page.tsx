import type { Metadata } from 'next';
import Link from 'next/link';

import { categoryBadgeClass, tagBadgeClass } from './badges';
import { getPosts, type Post } from '@/lib/blog';

export const metadata: Metadata = {
  title: 'Blog',
  description:
    'Example neuroscience studies you can run end-to-end in Universal Brain Studio — one protocol per recording modality: EEG, MEG, iEEG, fMRI and fNIRS.',
  alternates: {
    canonical: '/blog/',
    types: { 'application/rss+xml': '/blog/rss.xml' },
  },
  openGraph: {
    title: 'Blog — Universal Brain Extensions',
    description:
      'Example neuroscience studies you can run end-to-end in Universal Brain Studio.',
    url: '/blog/',
  },
};

const Meta = ({ post }: { post: Post }) => (
  <div className="flex flex-wrap items-center gap-2">
    {post.category && (
      <span className={categoryBadgeClass(post.category)}>{post.category}</span>
    )}
    {post.tags.map((t) => (
      <span key={t} className={tagBadgeClass(t)}>
        {t}
      </span>
    ))}
    <span className="text-base-content/40 ml-auto font-mono text-xs">
      {[post.date, `${post.readingTime} min read`].filter(Boolean).join(' · ')}
    </span>
  </div>
);

const BlogPage = () => {
  const posts = getPosts();
  const featured = posts.filter((p) => p.featured);
  const rest = posts.filter((p) => !p.featured);
  return (
    <main className="mx-auto w-full max-w-3xl px-5 py-20">
      <h1 className="text-base-content m-0 text-4xl leading-tight">
        Studies you can run in the studio
      </h1>
      <p className="text-base-content/60 mt-3 text-lg">
        Example protocols mapped onto the app&apos;s workspaces and engine
        methods — from offline decoding studies to live-acquisition pipelines.
      </p>
      <div className="mt-10 flex flex-col gap-4">
        {featured.map((p) => (
          <Link
            key={p.slug}
            href={`/blog/${p.slug}/`}
            className="card border-primary bg-base-100 hover:border-primary rounded-2xl border p-6 no-underline transition-colors">
            <Meta post={p} />
            <h2 className="text-base-content mt-2 mb-1 text-xl font-bold">
              {p.title}
            </h2>
            {p.description && (
              <p className="text-base-content/60 m-0 text-sm">
                {p.description}
              </p>
            )}
          </Link>
        ))}
        {rest.map((p) => (
          <Link
            key={p.slug}
            href={`/blog/${p.slug}/`}
            className="card border-base-300 bg-base-100 hover:border-primary rounded-2xl border p-6 no-underline transition-colors">
            <Meta post={p} />
            <h2 className="text-base-content mt-2 mb-1 text-lg font-bold">
              {p.title}
            </h2>
            {p.description && (
              <p className="text-base-content/60 m-0 text-sm">
                {p.description}
              </p>
            )}
          </Link>
        ))}
      </div>
    </main>
  );
};

export default BlogPage;
