import { describe, expect, it } from 'vitest';

import {
  categoryBadgeClass,
  provenanceBadgeClass,
  provenanceLabel,
  tagBadgeClass,
} from './badges';

describe('badges', () => {
  it('maps known categories and falls back to neutral', () => {
    expect(categoryBadgeClass('methods')).toContain('badge-secondary');
    expect(categoryBadgeClass('unknown')).toContain('badge-neutral');
  });

  it('assigns deterministic tag colours', () => {
    expect(tagBadgeClass('eeg')).toBe(tagBadgeClass('eeg'));
    expect(tagBadgeClass('eeg')).toMatch(/^badge badge-sm badge-/);
  });

  it('builds provenance labels and handles missing fields', () => {
    expect(provenanceBadgeClass()).toContain('badge-outline');
    expect(
      provenanceLabel({
        dataProvenance: 'synthetic',
        acquisition: 'simulated',
        modelExecution: 'actual',
      })
    ).toBe('synthetic data · simulated acquisition · actual model inference');
    expect(provenanceLabel({ dataProvenance: 'none' })).toBe('no dataset');
    expect(provenanceLabel({ modelExecution: 'none' })).toBe(
      'no model execution'
    );
    expect(provenanceLabel({})).toBeUndefined();
    expect(provenanceLabel({ dataProvenance: 'bogus' })).toBeUndefined();
  });
});
