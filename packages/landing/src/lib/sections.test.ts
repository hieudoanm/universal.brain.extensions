import { describe, expect, it } from 'vitest';

import { DOC_SECTIONS, sectionLabel } from './sections';

describe('DOC_SECTIONS', () => {
  it('defines the docs groups in sidebar order', () => {
    expect(DOC_SECTIONS).toEqual([
      { id: 'getting-started', label: 'Getting started' },
      { id: 'pipeline', label: 'Pipelines' },
      { id: 'adapters', label: 'Adapters' },
      { id: 'concepts', label: 'Concepts' },
      { id: 'guides', label: 'Guides' },
      { id: 'api-reference', label: 'API reference' },
      { id: 'studio', label: 'Studio' },
    ]);
  });
});

describe('sectionLabel', () => {
  it('returns the label for a known section', () => {
    expect(sectionLabel('getting-started')).toBe('Getting started');
    expect(sectionLabel('api-reference')).toBe('API reference');
  });

  it('falls back to the raw id for unknown sections', () => {
    expect(sectionLabel('unknown')).toBe('unknown');
    expect(sectionLabel('')).toBe('');
  });
});
