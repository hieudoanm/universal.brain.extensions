import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import CTA from './CTA';

describe('CTA', () => {
  it('renders title, description and both actions', () => {
    render(
      <CTA
        title="Get started today"
        description="Do the thing"
        primary={{ label: 'Download', href: '/downloads' }}
        secondary={{
          label: 'Source',
          href: 'https://example.com',
          external: true,
        }}
      />
    );
    expect(
      screen.getByRole('heading', { name: 'Get started today' })
    ).toBeTruthy();
    expect(screen.getByText('Do the thing')).toBeTruthy();
    expect(
      screen.getByRole('link', { name: 'Download' }).getAttribute('href')
    ).toBe('/downloads');
    const source = screen.getByRole('link', { name: 'Source' });
    expect(source.getAttribute('target')).toBe('_blank');
  });

  it('renders in-page anchor links as plain anchors', () => {
    render(
      <CTA
        title="Anchor"
        description="desc"
        primary={{ label: 'Jump', href: '#features' }}
      />
    );
    const link = screen.getByRole('link', { name: 'Jump' });
    expect(link.getAttribute('href')).toBe('#features');
    expect(link.tagName).toBe('A');
  });

  it('renders without a secondary action', () => {
    render(
      <CTA
        title="Only primary"
        description="desc"
        primary={{ label: 'Go', href: '/x/' }}
      />
    );
    expect(screen.getByRole('link', { name: 'Go' })).toBeTruthy();
    expect(screen.getAllByRole('link')).toHaveLength(1);
  });
});
