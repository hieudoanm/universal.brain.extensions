import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';

import ThemeToggle, { DARK_THEME, LIGHT_THEME } from './ThemeToggle';

describe('ThemeToggle', () => {
  beforeEach(() => {
    document.documentElement.removeAttribute('data-theme');
    localStorage.clear();
  });

  it('toggles data-theme and persists to localStorage', () => {
    document.documentElement.setAttribute('data-theme', DARK_THEME);
    render(<ThemeToggle />);
    const btn = screen.getByRole('button', { name: /toggle dark mode/i });

    fireEvent.click(btn);
    expect(document.documentElement.getAttribute('data-theme')).toBe(
      LIGHT_THEME
    );
    expect(localStorage.getItem('ubx-theme')).toBe(LIGHT_THEME);

    fireEvent.click(btn);
    expect(document.documentElement.getAttribute('data-theme')).toBe(
      DARK_THEME
    );
    expect(localStorage.getItem('ubx-theme')).toBe(DARK_THEME);
  });

  it('applies a custom className', () => {
    const { container } = render(<ThemeToggle className="custom-cls" />);
    expect(container.querySelector('.custom-cls')).toBeTruthy();
  });
});
