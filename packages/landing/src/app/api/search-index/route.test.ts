import { describe, expect, it } from 'vitest';

import { GET } from './route';

describe('search-index route', () => {
  it('returns a JSON array of doc entries', async () => {
    const res = GET();
    expect(res).toBeInstanceOf(Response);
    const data = await res.json();
    expect(Array.isArray(data)).toBe(true);
    expect(data.length).toBe(15);
    const first = data[0];
    expect(first).toHaveProperty('slug');
    expect(first).toHaveProperty('title');
    expect(first).toHaveProperty('section');
    expect(first).toHaveProperty('headings');
    expect(first).toHaveProperty('text');
  });
});
