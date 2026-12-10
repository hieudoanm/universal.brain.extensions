import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Hero from './Hero';

const PROPS = {
  title: 'Hello world',
  description: 'A description',
  primary: { label: 'Get started', href: '/downloads' },
  stats: [
    { value: '5', label: 'modalities' },
    { value: '7', label: 'workspaces' },
  ],
};

describe('Hero', () => {
  it('renders title, description, primary CTA and stats', () => {
    render(<Hero {...PROPS}>child content</Hero>);
    expect(screen.getByRole('heading', { name: 'Hello world' })).toBeTruthy();
    expect(screen.getByText('A description')).toBeTruthy();
    const cta = screen.getByRole('link', { name: 'Get started' });
    expect(cta.getAttribute('href')).toBe('/downloads');
    expect(screen.getByText('5')).toBeTruthy();
    expect(screen.getByText('modalities')).toBeTruthy();
    expect(screen.getByText('child content')).toBeTruthy();
  });

  it('renders an external secondary link when provided', () => {
    render(
      <Hero
        {...PROPS}
        secondary={{
          label: 'Source',
          href: 'https://example.com',
          external: true,
        }}
      />
    );
    const link = screen.getByRole('link', { name: 'Source' });
    expect(link.getAttribute('href')).toBe('https://example.com');
    expect(link.getAttribute('target')).toBe('_blank');
  });

  it('renders an anchor secondary link for #-hrefs', () => {
    render(
      <Hero {...PROPS} secondary={{ label: 'Jump', href: '#features' }} />
    );
    const link = screen.getByRole('link', { name: 'Jump' });
    expect(link.getAttribute('href')).toBe('#features');
    expect(link.getAttribute('target')).toBeNull();
  });
});
