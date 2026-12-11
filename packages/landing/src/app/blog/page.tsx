import type { Metadata } from 'next';

import PostList from './PostList';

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

const BlogPage = () => (
  <main className="mx-auto w-full max-w-3xl px-5 py-20">
    <h1 className="text-base-content m-0 text-4xl leading-tight">
      Neuroscience, neural foundation models and reproducible research
    </h1>
    <p className="text-base-content/60 mt-3 text-lg">
      Technical articles, reproducible experiments and engineering insights
      exploring how neural foundation models can support computational
      neuroscience — every study ships with an executable notebook and an honest
      account of what the evidence does and does not show.
    </p>
    <PostList page={1} />
  </main>
);

export default BlogPage;
