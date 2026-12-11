import type { Metadata } from 'next';
import Link from 'next/link';

import {
  categoryBadgeClass,
  provenanceBadgeClass,
  provenanceLabel,
  tagBadgeClass,
} from './badges';
import { getPosts, type Post } from '@/lib/blog';

export const metadata: Metadata = {
  title: 'Blog',
  description:
    'Neuroscience, neural foundation models and reproducible research — technical articles and executable studies built on the Universal Brain model.',
  alternates: {
    canonical: '/blog/',
    types: { 'application/rss+xml': '/blog/rss.xml' },
  },
  openGraph: {
    title: 'Blog — Universal Brain Extensions',
    description:
      'Technical articles, reproducible experiments and engineering insights exploring how neural foundation models can support computational neuroscience.',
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
        Neuroscience, neural foundation models and reproducible research
      </h1>
      <p className="text-base-content/60 mt-3 text-lg">
        Technical articles, reproducible experiments and engineering insights
        exploring how neural foundation models can support computational
        neuroscience — every study ships with an executable notebook and an
        honest account of what the evidence does and does not show.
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
