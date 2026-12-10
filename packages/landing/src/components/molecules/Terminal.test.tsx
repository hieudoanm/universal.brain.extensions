import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Terminal from './Terminal';

describe('Terminal', () => {
  it('renders plain lines', () => {
    const { container } = render(<Terminal lines={['hello world']} />);
    expect(container.textContent).toContain('hello world');
    expect(container.querySelectorAll('pre')).toHaveLength(1);
  });

  it('renders prompt lines with a data-prefix', () => {
    const { container } = render(<Terminal lines={['$ pnpm build']} />);
    const pre = container.querySelector('pre');
    expect(pre?.getAttribute('data-prefix')).toBe('$');
    expect(container.textContent).toContain('pnpm');
    expect(container.textContent).toContain('build');
  });

  it('highlights commands, flags, strings, urls, keys and errors', () => {
    const { container } = render(
      <Terminal
        lines={[
          '$ curl -fsSL https://example.com "a file.txt"',
          'ERROR: something failed',
          'KEY=value pnpm test',
        ]}
      />
    );
    const spans = [...container.querySelectorAll('span')].map(
      (s) => s.className
    );
    expect(spans.some((c) => c.includes('text-sky-300'))).toBe(true); // cmd
    expect(spans.some((c) => c.includes('text-amber-400'))).toBe(true); // flag
    expect(spans.some((c) => c.includes('text-cyan-300'))).toBe(true); // url
    expect(spans.some((c) => c.includes('text-green-300'))).toBe(true); // str
    expect(spans.some((c) => c.includes('text-violet-300'))).toBe(true); // key
    expect(spans.some((c) => c.includes('text-red-400'))).toBe(true); // err
  });

  it('renders multiple lines', () => {
    const { container } = render(<Terminal lines={['one', 'two', 'three']} />);
    expect(container.querySelectorAll('pre')).toHaveLength(3);
  });
});
