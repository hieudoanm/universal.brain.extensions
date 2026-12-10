import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import ErrorPage from './error';
import GlobalError from './global-error';
import Loading from './loading';
import NotFound from './not-found';

describe('NotFound', () => {
  it('renders 404 and a home link', () => {
    render(<NotFound />);
    expect(screen.getByRole('heading', { name: '404' })).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Back home' })).toBeTruthy();
  });
});

describe('Error', () => {
  it('renders the error message and reset button', () => {
    const reset = vi.fn();
    render(<ErrorPage error={new Error('boom')} reset={reset} />);
    expect(screen.getByText('boom')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(reset).toHaveBeenCalled();
  });
});

describe('GlobalError', () => {
  it('renders html/body with the error and reset', () => {
    const reset = vi.fn();
    render(<GlobalError error={new Error('global boom')} reset={reset} />);
    expect(screen.getAllByText('global boom').length).toBeGreaterThan(0);
    fireEvent.click(screen.getAllByRole('button', { name: 'Try again' })[0]);
    expect(reset).toHaveBeenCalled();
  });
});

describe('Loading', () => {
  it('renders a spinner', () => {
    const { container } = render(<Loading />);
    expect(container.querySelector('.loading-spinner')).toBeTruthy();
  });
});
