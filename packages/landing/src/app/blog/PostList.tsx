import Link from 'next/link';

import {
  categoryBadgeClass,
  provenanceBadgeClass,
  provenanceLabel,
  tagBadgeClass,
} from './badges';
import { getPosts, type Post } from '@/lib/blog';

export const PAGE_SIZE = 10;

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

const PostCard = ({ post }: { post: Post }) => (
  <Link
    href={`/blog/${post.slug}/`}
    className={`card rounded-2xl border p-6 no-underline transition-colors ${
      post.featured
        ? 'border-primary bg-base-100 hover:border-primary'
        : 'border-base-300 bg-base-100 hover:border-primary'
    }`}>
    <Meta post={post} />
    <h2
      className={`text-base-content mt-2 mb-1 font-bold ${
        post.featured ? 'text-xl' : 'text-lg'
      }`}>
      {post.title}
    </h2>
    {post.description && (
      <p className="text-base-content/60 m-0 text-sm">{post.description}</p>
    )}
  </Link>
);

const Pagination = ({
  page,
  pageCount,
}: {
  page: number;
  pageCount: number;
}) => {
  if (pageCount <= 1) return null;
  const pages = Array.from({ length: pageCount }, (_, i) => i + 1);
  const href = (n: number) => (n === 1 ? '/blog/' : `/blog/page/${n}/`);
  return (
    <nav
      className="border-base-300 mt-10 flex flex-wrap items-center justify-between gap-3 border-t pt-6"
      aria-label="Blog pagination">
      <p className="text-base-content/50 m-0 text-sm">
        Page {page} of {pageCount}
      </p>
      <div className="flex flex-wrap gap-2">
        {page > 1 && (
          <Link
            href={href(page - 1)}
            className="btn btn-ghost btn-sm no-underline">
            ← Newer
          </Link>
        )}
        {pages.map((n) => (
          <Link
            key={n}
            href={href(n)}
            aria-current={n === page ? 'page' : undefined}
            className={`btn btn-sm no-underline ${
              n === page ? 'btn-primary' : 'btn-ghost'
            }`}>
            {n}
          </Link>
        ))}
        {page < pageCount && (
          <Link
            href={href(page + 1)}
            className="btn btn-ghost btn-sm no-underline">
            Older →
          </Link>
        )}
      </div>
    </nav>
  );
};

export const pageCount = (total: number) =>
  Math.max(1, Math.ceil(total / PAGE_SIZE));

const PostList = ({ page }: { page: number }) => {
  const posts = getPosts();
  const total = posts.length;
  const pages = pageCount(total);
  const start = (page - 1) * PAGE_SIZE;
  const slice = posts.slice(start, start + PAGE_SIZE);
  return (
    <>
      <p className="text-base-content/50 m-0 mt-6 font-mono text-xs">
        Showing {start + 1}–{Math.min(start + PAGE_SIZE, total)} of {total}{' '}
        articles
      </p>
      <div className="mt-4 flex flex-col gap-4">
        {slice.map((p) => (
          <PostCard key={p.slug} post={p} />
        ))}
      </div>
      <Pagination page={page} pageCount={pages} />
    </>
  );
};

export default PostList;
