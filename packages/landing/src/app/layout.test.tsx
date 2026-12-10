import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import RootLayout, { metadata } from './layout';

vi.mock('next/font/google', () => ({
  Inter: () => ({ className: 'inter-font' }),
}));

describe('RootLayout', () => {
  it('renders navbar, children and footer with the dark theme', () => {
    const { container } = render(
      <RootLayout>
        <div>page content</div>
      </RootLayout>
    );
    // theme is applied client-side by the init script (ubx-theme -> ubx-dark)
    expect(container.innerHTML).toContain('ubx-theme');
    expect(container.innerHTML).toContain('ubx-dark');
    expect(screen.getByText('page content')).toBeTruthy();
    expect(
      screen.getAllByText('Universal Brain Extensions').length
    ).toBeGreaterThan(0);
    // theme init script is inlined
    expect(container.querySelector('script')).toBeTruthy();
    // JSON-LD present
    expect(
      container.querySelector('script[type="application/ld+json"]')
    ).toBeTruthy();
  });
});

describe('layout metadata', () => {
  it('has site name, description and open graph', () => {
    expect(metadata.title).toBeTruthy();
    expect(metadata.description).toBeTruthy();
    expect(metadata.openGraph?.siteName).toBe('Universal Brain Extensions');
    expect(metadata.openGraph?.images).toEqual([
      expect.objectContaining({ url: '/og.png', width: 1200, height: 630 }),
    ]);
  });
});
