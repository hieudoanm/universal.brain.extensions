import type { Metadata } from 'next';
import Link from 'next/link';
import { notFound } from 'next/navigation';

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
  };
};

const BlogPostPage = async ({ params }: BlogPostPageProps) => {
  const { slug } = await params;
  const post = getPost(slug);
  if (!post) notFound();

  return (
    <main className="mx-auto w-full max-w-3xl px-5 py-20">
      <Link
        href="/blog/"
        className="text-primary text-sm no-underline hover:underline">
        ← All studies
      </Link>
      <header className="mt-4 mb-8">
        <div className="flex flex-wrap items-center gap-2">
          {post.tags.map((t) => (
            <span key={t} className="badge badge-sm badge-outline">
              {t}
            </span>
          ))}
          {post.date && (
            <span className="text-base-content/40 ml-auto font-mono text-xs">
              {post.date}
            </span>
          )}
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
    </main>
  );
};

export default BlogPostPage;
