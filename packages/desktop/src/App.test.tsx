import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App';

vi.mock('./app/Shell', () => ({
  Shell: () => <div>shell-stub</div>,
}));

describe('App', () => {
  it('renders the Shell', () => {
    render(<App />);
    expect(screen.getByText('shell-stub')).toBeInTheDocument();
  });
});
