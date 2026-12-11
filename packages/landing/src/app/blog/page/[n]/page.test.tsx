import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import BlogPageN, { generateMetadata, generateStaticParams } from './page';

vi.mock('next/navigation', () => ({
  notFound: () => {
    throw new Error('NEXT_NOT_FOUND');
  },
}));

const renderPage = async (n: string) => {
  const el = await BlogPageN({ params: Promise.resolve({ n }) });
  return render(el);
};

describe('blog pagination', () => {
  it('generates static params for pages 2+', () => {
    expect(generateStaticParams()).toEqual([{ n: '2' }]);
  });

  it('renders page 2 with the remaining articles and counts', async () => {
    await renderPage('2');
    expect(screen.getByText(/Articles 11–20 of 20/)).toBeTruthy();
    expect(screen.getByText(/Showing 11–20 of 20 articles/)).toBeTruthy();
    expect(screen.getByText('Page 2 of 2')).toBeTruthy();
    expect(
      screen.getByRole('link', { name: /calibration and uncertainty/i })
    ).toBeTruthy();
    expect(screen.getByRole('link', { name: /cross-modal/i })).toBeTruthy();
    expect(screen.getByRole('link', { name: /newer/i })).toBeTruthy();
    expect(screen.queryByRole('link', { name: /older/i })).toBeNull();
  });

  it('calls notFound for out-of-range pages', async () => {
    await expect(renderPage('3')).rejects.toThrow('NEXT_NOT_FOUND');
    await expect(renderPage('0')).rejects.toThrow('NEXT_NOT_FOUND');
    await expect(renderPage('abc')).rejects.toThrow('NEXT_NOT_FOUND');
  });

  it('generates canonical metadata per page', async () => {
    const meta = await generateMetadata({
      params: Promise.resolve({ n: '2' }),
    });
    expect(meta.alternates?.canonical).toBe('/blog/page/2/');
    const bad = await generateMetadata({
      params: Promise.resolve({ n: '9' }),
    });
    expect(bad).toEqual({});
  });
});
