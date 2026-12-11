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
    // page 1 shows the first PAGE_SIZE posts and pagination controls
    expect(screen.getByText(/Showing 1–10 of 20 articles/)).toBeTruthy();
    expect(screen.getByText('Page 1 of 2')).toBeTruthy();
    expect(screen.getByRole('link', { name: /older/i })).toBeTruthy();
    expect(screen.queryByRole('link', { name: /newer/i })).toBeNull();
    // posts on page 2 are not rendered here
    expect(
      screen.queryByRole('link', { name: /calibration and uncertainty/i })
    ).toBeNull();
  });
});

describe('blog metadata', () => {
  it('sets title and canonical', () => {
    expect(metadata.title).toBe('Blog');
    expect(metadata.alternates?.canonical).toBe('/blog/');
  });
});
