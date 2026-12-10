import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Downloads, { metadata } from './page';

describe('Downloads page', () => {
  it('renders the title, app cells and panels', () => {
    render(<Downloads />);
    expect(
      screen.getByRole('heading', {
        name: 'Download Universal Brain Studio',
      })
    ).toBeTruthy();
    expect(screen.getByText('Desktop (x86_64)')).toBeTruthy();
    expect(screen.getByText('Desktop (ARM)')).toBeTruthy();
    expect(screen.getByText('macOS (Intel)')).toBeTruthy();
    expect(screen.getByText('macOS (Apple Silicon)')).toBeTruthy();
    expect(screen.getByText('Windows')).toBeTruthy();
    expect(screen.getByText('Windows (ARM)')).toBeTruthy();
    expect(screen.getByText('Linux')).toBeTruthy();
    expect(screen.getByText('Linux (ARM)')).toBeTruthy();
    expect(screen.getByText('Build from source')).toBeTruthy();
    expect(screen.getByText('Source code')).toBeTruthy();
  });

  it('shows the release link and install command', () => {
    render(<Downloads />);
    const releaseLinks = screen.getAllByRole('link', {
      name: 'latest release',
    });
    expect(releaseLinks[0].getAttribute('href')).toContain('/releases/latest');
    expect(screen.getAllByText(/scripts\/setup\.sh/).length).toBeGreaterThan(0);
  });
});

describe('downloads metadata', () => {
  it('sets title and canonical', () => {
    expect(metadata.title).toBe('Downloads');
    expect(metadata.alternates?.canonical).toBe('/downloads/');
  });
});
