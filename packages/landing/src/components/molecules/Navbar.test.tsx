import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Navbar from './Navbar';

const PROPS = {
  name: 'Test App',
  logoSrc: '/logo.svg',
  links: [
    { label: 'Downloads', href: '/downloads/' },
    { label: 'Docs', href: '/docs/' },
    { label: 'External', href: 'https://example.com' },
  ],
  githubUrl: 'https://github.com/example/repo',
};

describe('Navbar', () => {
  it('renders the name, logo and nav links', () => {
    render(<Navbar {...PROPS} />);
    expect(screen.getByText('Test App')).toBeTruthy();
    expect(screen.getByAltText('')).toBeTruthy();
    expect(screen.getAllByText('Downloads').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Docs').length).toBeGreaterThan(0);
    expect(
      screen.getAllByRole('link', { name: /external/i })[0].getAttribute('href')
    ).toBe('https://example.com');
  });

  it('links the GitHub button to githubUrl', () => {
    render(<Navbar {...PROPS} />);
    const links = screen.getAllByRole('link', { name: /github/i });
    expect(links[0].getAttribute('href')).toBe(PROPS.githubUrl);
  });

  it('toggles a nav group dropdown open and closed', () => {
    render(
      <Navbar
        {...PROPS}
        groups={[
          {
            label: 'Apps',
            items: [{ label: 'Wrapped', href: '/apps/wrapped/' }],
          },
        ]}
      />
    );
    const toggle = screen.getAllByRole('button', { name: /apps/i })[0];
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByText('Wrapped')).toBeNull();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getAllByText('Wrapped').length).toBeGreaterThan(0);

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(screen.queryByText('Wrapped')).toBeNull();
  });

  it('renders without a logo', () => {
    const { container } = render(<Navbar {...PROPS} logoSrc={undefined} />);
    expect(container.querySelector('img')).toBeNull();
  });

  it('toggles the mobile menu and closes it on navigation', () => {
    render(
      <Navbar
        {...PROPS}
        groups={[
          {
            label: 'Apps',
            items: [{ label: 'Wrapped', href: '/apps/wrapped/' }],
          },
        ]}
      />
    );
    const toggle = screen.getByRole('button', { name: 'Open menu' });
    expect(screen.queryByRole('navigation', { name: 'Mobile' })).toBeNull();

    fireEvent.click(toggle);
    const mobileNav = screen.getByRole('navigation', { name: 'Mobile' });
    expect(mobileNav).toBeTruthy();
    expect(screen.getAllByText('Wrapped').length).toBeGreaterThan(0);
    expect(screen.getByRole('button', { name: 'Close menu' })).toBeTruthy();

    fireEvent.click(within(mobileNav).getByText('Docs'));
    expect(screen.queryByRole('navigation', { name: 'Mobile' })).toBeNull();
  });
});
