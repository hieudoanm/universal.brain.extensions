import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Footer from './Footer';
import SectionHead from './SectionHead';

describe('Footer', () => {
  it('renders name, tagline, github and readme links', () => {
    render(
      <Footer
        name="Test App"
        tagline="a tagline"
        githubUrl="https://github.com/example/repo"
      />
    );
    expect(screen.getByText(/Test App/)).toBeTruthy();
    expect(screen.getByText('a tagline')).toBeTruthy();
    const links = screen.getAllByRole('link');
    expect(
      links.some(
        (l) => l.getAttribute('href') === 'https://github.com/example/repo'
      )
    ).toBe(true);
    expect(
      links.some(
        (l) =>
          l.getAttribute('href') === 'https://github.com/example/repo#readme'
      )
    ).toBe(true);
  });
});

describe('SectionHead', () => {
  it('renders title and description', () => {
    render(<SectionHead title="Section" description="Section desc" />);
    expect(screen.getByRole('heading', { name: 'Section' })).toBeTruthy();
    expect(screen.getByText('Section desc')).toBeTruthy();
  });
});
