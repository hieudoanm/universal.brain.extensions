import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import BlogPage, { metadata } from './page';

describe('blog index', () => {
  it('renders the heading and every study post', () => {
    render(<BlogPage />);
    expect(
      screen.getByRole('heading', {
        name: /neuroscience, neural foundation models/i,
      })
    ).toBeTruthy();
    expect(
      screen.getByRole('link', { name: /scoring a night of sleep/i })
    ).toBeTruthy();
    expect(
      screen.getByRole('link', { name: /decoding typed sentences/i })
    ).toBeTruthy();
    expect(
      screen.getByRole('link', { name: /detecting seizures/i })
    ).toBeTruthy();
    expect(screen.getByRole('link', { name: /cortical fmri/i })).toBeTruthy();
    expect(
      screen.getByRole('link', { name: /motor imagery from fnirs/i })
    ).toBeTruthy();
  });
});

describe('blog metadata', () => {
  it('sets title and canonical', () => {
    expect(metadata.title).toBe('Blog');
    expect(metadata.alternates?.canonical).toBe('/blog/');
  });
});
