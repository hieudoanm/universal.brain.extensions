import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import HomePage, { metadata } from './page';

describe('HomePage', () => {
  it('renders hero, features, steps and CTA', () => {
    render(<HomePage />);
    expect(
      screen.getByRole('heading', {
        name: /open extensions for the universal brain model/i,
      })
    ).toBeTruthy();
    expect(screen.getByText('What it does')).toBeTruthy();
    expect(screen.getByText('How it works')).toBeTruthy();
    expect(screen.getByText('Create a project')).toBeTruthy();
    expect(screen.getByText('Import recordings')).toBeTruthy();
    expect(screen.getByText('Analyse and report')).toBeTruthy();
    expect(
      screen.getByRole('heading', { name: /your recordings deserve/i })
    ).toBeTruthy();
  });

  it('links to downloads and docs', () => {
    render(<HomePage />);
    const hrefs = screen
      .getAllByRole('link')
      .map((l) => l.getAttribute('href'));
    expect(hrefs).toContain('/downloads');
    expect(hrefs.some((h) => h && h.startsWith('/docs'))).toBe(true);
  });

  it('shows the engine worker card', () => {
    render(<HomePage />);
    expect(
      screen.getAllByText('universal_brain_engine.worker').length
    ).toBeGreaterThan(0);
    expect(screen.getByText(/datasets.inspect/)).toBeTruthy();
  });
});

describe('home metadata', () => {
  it('sets the canonical path', () => {
    expect(metadata.alternates?.canonical).toBe('/');
  });
});
