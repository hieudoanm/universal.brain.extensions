import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import DocsPage, { generateMetadata, generateStaticParams } from './page';

vi.mock('next/navigation', () => ({
  notFound: () => {
    throw new Error('NEXT_NOT_FOUND');
  },
  useRouter: () => ({ push: vi.fn() }),
}));

const renderDoc = async (slug: string[] = []) => {
  const el = await DocsPage({ params: Promise.resolve({ slug }) });
  return render(el);
};

describe('docs page', () => {
  it('generateStaticParams covers every doc', () => {
    const params = generateStaticParams();
    expect(params.length).toBe(20);
    expect(params).toContainEqual({ slug: [] });
    expect(params).toContainEqual({
      slug: ['getting-started', 'installation'],
    });
  });

  it('renders the docs index with search and sidebar', async () => {
    await renderDoc();
    expect(screen.getByLabelText('Search docs')).toBeTruthy();
    expect(screen.getByText('Documentation')).toBeTruthy();
    // section label + index heading both render "Getting started"
    expect(screen.getAllByText('Getting started').length).toBeGreaterThan(0);
    expect(screen.getAllByText('API reference').length).toBeGreaterThan(0);
  });

  it('renders a doc page with its title and content', async () => {
    await renderDoc(['concepts', 'architecture']);
    expect(screen.getByRole('heading', { name: /architecture/i })).toBeTruthy();
    expect(screen.getAllByText(/stdio JSONL/i).length).toBeGreaterThan(0);
    // prev/next nav
    expect(screen.getByText('Previous')).toBeTruthy();
    expect(screen.getByText('Next')).toBeTruthy();
  });

  it('renders the first doc without a previous link', async () => {
    await renderDoc(['getting-started', 'installation']);
    expect(screen.queryByText('Previous')).toBeNull();
    expect(screen.getByText('Next')).toBeTruthy();
  });

  it('links a doc whose next page is the index back to /docs/', async () => {
    const { getDocPages } = await import('@/lib/docs');
    const pages = getDocPages();
    const i = pages.findIndex((p) => p.slug === '');
    const prev = i > 0 ? pages[i - 1] : pages.at(-1)!;
    await renderDoc(prev.slug ? prev.slug.split('/') : []);
    const next = screen.getByText('Next').closest('a');
    expect(next?.getAttribute('href')).toBe('/docs');
  });

  it('calls notFound for an unknown slug', async () => {
    await expect(renderDoc(['does-not-exist'])).rejects.toThrow(
      'NEXT_NOT_FOUND'
    );
  });

  it('generates metadata from the doc title', async () => {
    const meta = await generateMetadata({
      params: Promise.resolve({ slug: ['concepts', 'architecture'] }),
    });
    expect(meta.title).toBeTruthy();
    expect(meta.alternates?.canonical).toBe('/docs/concepts/architecture/');
  });

  it('generates fallback metadata for the index', async () => {
    const meta = await generateMetadata({
      params: Promise.resolve({ slug: [] }),
    });
    expect(meta.title).toBeTruthy();
  });
});
