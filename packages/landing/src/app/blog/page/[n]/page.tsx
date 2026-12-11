import type { Metadata } from 'next';
import { notFound } from 'next/navigation';

import { getPosts } from '@/lib/blog';
import PostList, { PAGE_SIZE, pageCount } from '../../PostList';

interface PageProps {
  params: Promise<{ n: string }>;
}

export const generateStaticParams = () => {
  const pages = pageCount(getPosts().length);
  return Array.from({ length: pages - 1 }, (_, i) => ({ n: String(i + 2) }));
};

export const generateMetadata = async ({
  params,
}: PageProps): Promise<Metadata> => {
  const { n } = await params;
  const page = Number(n);
  if (
    !Number.isInteger(page) ||
    page < 2 ||
    page > pageCount(getPosts().length)
  )
    return {};
  return {
    title: `Blog — page ${page}`,
    description:
      'Neuroscience, neural foundation models and reproducible research — technical articles and executable studies built on the Universal Brain model.',
    alternates: { canonical: `/blog/page/${page}/` },
  };
};

const BlogPageN = async ({ params }: PageProps) => {
  const { n } = await params;
  const page = Number(n);
  const pages = pageCount(getPosts().length);
  if (!Number.isInteger(page) || page < 2 || page > pages) notFound();
  const start = (page - 1) * PAGE_SIZE;
  const end = Math.min(start + PAGE_SIZE, getPosts().length);
  return (
    <main className="mx-auto w-full max-w-3xl px-5 py-20">
      <h1 className="text-base-content m-0 text-4xl leading-tight">
        Neuroscience, neural foundation models and reproducible research
      </h1>
      <p className="text-base-content/50 mt-3 font-mono text-xs">
        Articles {start + 1}–{end} of {getPosts().length}
      </p>
      <PostList page={page} />
    </main>
  );
};

export default BlogPageN;
