import type { Metadata } from 'next';
import Link from 'next/link';

import { getPosts } from '@/lib/blog';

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

const BlogPage = () => {
  const posts = getPosts();
  return (
    <main className="mx-auto w-full max-w-3xl px-5 py-20">
      <h1 className="text-base-content m-0 text-4xl leading-tight">
        Studies you can run in the studio
      </h1>
      <p className="text-base-content/60 mt-3 text-lg">
        Five example protocols — one per modality the Universal Brain Model
        reads. Each maps a real research question onto the app&apos;s workspaces
        and engine methods, so you can follow it step by step.
      </p>
      <div className="mt-10 flex flex-col gap-4">
        {posts.map((p) => (
          <Link
            key={p.slug}
            href={`/blog/${p.slug}/`}
            className="card border-base-300 bg-base-100 hover:border-primary rounded-2xl border p-6 no-underline transition-colors">
            <div className="flex flex-wrap items-center gap-2">
              {p.tags.map((t) => (
                <span key={t} className="badge badge-sm">
                  {t}
                </span>
              ))}
              {p.date && (
                <span className="text-base-content/40 ml-auto font-mono text-xs">
                  {p.date}
                </span>
              )}
            </div>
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
