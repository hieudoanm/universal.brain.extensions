import { describe, expect, it } from 'vitest';

import manifest from './manifest';

describe('web manifest', () => {
  it('returns a standalone installable manifest', () => {
    const m = manifest();
    expect(m.name).toBe('Universal Brain Extensions');
    expect(m.short_name).toBe('UBX');
    expect(m.display).toBe('standalone');
    expect(m.start_url).toBe('/');
    expect(m.scope).toBe('/');
    expect(m.icons?.length).toBe(2);
    expect(m.icons?.[0]?.src).toBe('/favicon.svg');
  });
});
