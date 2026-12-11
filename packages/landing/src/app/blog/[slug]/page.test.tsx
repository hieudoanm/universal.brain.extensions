import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import BlogPostPage, { generateMetadata, generateStaticParams } from './page';

vi.mock('next/navigation', () => ({
  notFound: () => {
    throw new Error('NEXT_NOT_FOUND');
  },
}));

const renderPost = async (slug: string) => {
  const el = await BlogPostPage({ params: Promise.resolve({ slug }) });
  return render(el);
};

describe('blog post page', () => {
  it('generateStaticParams covers every post', () => {
    const params = generateStaticParams();
    expect(params).toHaveLength(20);
    expect(params).toContainEqual({ slug: 'eeg-sleep-staging-study' });
  });

  it('renders notebook, dataset and toc resources on a study post', async () => {
    await renderPost('eeg-first-embedding-study');
    expect(screen.getByText(/Notebook on GitHub/)).toBeTruthy();
    expect(screen.getByText(/Download .ipynb/)).toBeTruthy();
    expect(screen.getByText(/Dataset:/)).toBeTruthy();
    expect(screen.getAllByText('On this page').length).toBeGreaterThan(0);
    expect(screen.getByText('Previous')).toBeTruthy();
    expect(screen.getByText('Next')).toBeTruthy();
  });

  it('renders a post with title, tags and content', async () => {
    await renderPost('eeg-sleep-staging-study');
    expect(
      screen.getByRole('heading', { name: /scoring a night of sleep/i })
    ).toBeTruthy();
    expect(screen.getAllByText('eeg').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/run_inference/).length).toBeGreaterThan(0);
    expect(screen.getByRole('link', { name: /all studies/i })).toBeTruthy();
  });

  it('calls notFound for an unknown slug', async () => {
    await expect(renderPost('nope')).rejects.toThrow('NEXT_NOT_FOUND');
  });

  it('generates metadata from the post', async () => {
    const meta = await generateMetadata({
      params: Promise.resolve({ slug: 'meg-typing-decoding-study' }),
    });
    expect(meta.title).toContain('MEG');
    expect(meta.alternates?.canonical).toBe('/blog/meg-typing-decoding-study/');
  });
});
