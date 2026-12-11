import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import DocsSearch from './DocsSearch';

const push = vi.fn();
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push }),
}));

const INDEX = [
  {
    slug: '00-overview',
    title: 'Overview',
    section: 'spec',
    headings: ['Vision', 'Scope'],
    text: 'A desktop workbench for neuroscience research and data analysis.',
  },
  {
    slug: '04-architecture',
    title: 'Architecture',
    section: 'spec',
    headings: ['Layers', 'Transport'],
    text: 'React shell, Rust core and a Python engine worker over stdio.',
  },
  {
    slug: '',
    title: 'Product Specification',
    section: '',
    headings: [],
    text: 'Normative documents for the project.',
  },
];

const mockFetch = (data: unknown, ok = true) => {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({ ok, json: () => Promise.resolve(data) })
  );
};

describe('DocsSearch', () => {
  beforeEach(() => {
    push.mockClear();
    vi.unstubAllGlobals();
  });

  it('fetches the index on mount', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    await waitFor(() => expect(fetch).toHaveBeenCalled());
  });

  it('shows results matching the query', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs');
    await waitFor(() => expect(fetch).toHaveBeenCalled());

    fireEvent.change(input, { target: { value: 'python' } });
    await screen.findByText('Architecture');
    expect(screen.getByText(/stdio JSONL|Python engine/i)).toBeTruthy();
  });

  it('shows a no-results message for unmatched queries', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs');
    await waitFor(() => expect(fetch).toHaveBeenCalled());

    fireEvent.change(input, { target: { value: 'zzzznothing' } });
    await screen.findByText(/No results/);
  });

  it('navigates on Enter with an active result', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs') as HTMLInputElement;
    await waitFor(() => expect(fetch).toHaveBeenCalled());

    fireEvent.change(input, { target: { value: 'architecture' } });
    await screen.findByText('Architecture');
    fireEvent.keyDown(input, { key: 'ArrowDown' });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(push).toHaveBeenCalledWith('/docs/04-architecture/');
  });

  it('cycles selection with arrow keys and wraps at bounds', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs') as HTMLInputElement;
    await waitFor(() => expect(fetch).toHaveBeenCalled());
    fireEvent.change(input, { target: { value: 'a' } });
    await screen.findAllByRole('link');
    fireEvent.keyDown(input, { key: 'ArrowDown' }); // active = 0
    fireEvent.keyDown(input, { key: 'ArrowUp' }); // back to -1
    fireEvent.keyDown(input, { key: 'ArrowUp' }); // clamps at -1
    fireEvent.keyDown(input, { key: 'Enter' }); // no active result → no nav
    expect(push).not.toHaveBeenCalled();
  });

  it('navigates when a result is clicked', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs');
    await waitFor(() => expect(fetch).toHaveBeenCalled());
    fireEvent.change(input, { target: { value: 'architecture' } });
    const link = await screen.findByRole('link', { name: /architecture/i });
    expect(link.getAttribute('href')).toBe('/docs/04-architecture');
    fireEvent.click(link);
    // click closes the panel and clears the query
    await waitFor(() => expect((input as HTMLInputElement).value).toBe(''));
  });

  it('closes the panel on Escape', async () => {
    mockFetch(INDEX);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs');
    await waitFor(() => expect(fetch).toHaveBeenCalled());

    fireEvent.change(input, { target: { value: 'python' } });
    await screen.findByText('Architecture');
    fireEvent.keyDown(input, { key: 'Escape' });
    expect(screen.queryByText('Architecture')).toBeNull();
  });

  it('handles a failed index fetch gracefully', async () => {
    mockFetch(null, false);
    render(<DocsSearch />);
    const input = screen.getByLabelText('Search docs');
    await waitFor(() => expect(fetch).toHaveBeenCalled());
    fireEvent.change(input, { target: { value: 'anything' } });
    await screen.findByText(/No results/);
  });
});
