import { describe, expect, it } from 'vitest';

import { comparePosts, getPost, getPosts } from './blog';

describe('getPosts', () => {
  const posts = getPosts();

  it('loads the study and extensions posts in order', () => {
    expect(posts).toHaveLength(20);
    expect(posts.map((p) => p.slug)).toEqual([
      'universal-brain-extensions',
      'eeg-sleep-staging-study',
      'meg-typing-decoding-study',
      'ieeg-seizure-detection-study',
      'fmri-cifti-task-decoding-study',
      'fnirs-motor-imagery-study',
      'live-eeg-streaming-study',
      'eeg-first-embedding-study',
      'inside-universal-brain-study',
      'one-model-five-modalities-study',
      'data-leakage-neuroscience-study',
      'embedding-space-visualization-study',
      'representational-similarity-study',
      'reproducibility-audit-study',
      'temporal-representations-study',
      'eeg-decoding-bci-study',
      'embedding-vs-traditional-benchmark-study',
      'cross-modal-neural-representations-study',
      'neural-foundation-model-robustness-study',
      'neural-decoder-calibration-uncertainty-study',
    ]);
  });

  it('parses frontmatter into meta fields', () => {
    const eeg = posts[1];
    expect(eeg.title).toContain('sleep');
    expect(eeg.description).toBeTruthy();
    expect(eeg.date).toBe('2026-12-10');
    expect(eeg.tags).toEqual(['eeg', 'sleep', 'clinical']);
    expect(eeg.order).toBe(2);
    expect(posts[0].order).toBe(1);
  });

  it('parses extended frontmatter and computes reading time', () => {
    const announcement = posts[0];
    expect(announcement.featured).toBe(true);
    expect(announcement.category).toBe('platform');
    expect(announcement.related).toContain('live-eeg-streaming-study');
    const study = posts[1];
    expect(study.author).toBe('Hieu Doan');
    expect(study.notebook).toBe('modalities/eeg-sleep-staging-study.ipynb');
    expect(study.readingTime).toBeGreaterThan(0);
  });

  it('parses provenance, dataset and toc fields', () => {
    const study = posts.find((p) => p.slug === 'eeg-first-embedding-study');
    expect(study?.dataProvenance).toBe('real');
    expect(study?.acquisition).toBe('file-based');
    expect(study?.modelExecution).toBe('actual');
    expect(study?.scientificStatus).toBe('demonstration');
    expect(study?.dataset?.licence).toBe('ODC-By 1.0');
    expect(study?.toc.length).toBeGreaterThan(0);
    const announcement = posts[0];
    expect(announcement.dataProvenance).toBe('none');
    expect(announcement.dataset?.name).toBeTruthy();
  });

  it('renders markdown to html with heading ids', () => {
    const post = posts[1];
    expect(post.html).toContain('<h2 id=');
    expect(post.html).toContain('run_inference(');
  });
});

describe('comparePosts', () => {
  const base = {
    slug: 'x',
    title: 'X',
    tags: [],
    related: [],
    readingTime: 1,
    html: '',
    toc: [],
  };

  it('orders by explicit order, then date, then title', () => {
    expect(
      comparePosts({ ...base, order: 1 }, { ...base, order: 2 })
    ).toBeLessThan(0);
    expect(
      comparePosts({ ...base, order: 2 }, { ...base, order: 1 })
    ).toBeGreaterThan(0);
    expect(
      comparePosts({ ...base, order: 1 }, { ...base, date: '2020-01-01' })
    ).toBeLessThan(0);
    expect(
      comparePosts({ ...base, date: '2020-01-01' }, { ...base, order: 1 })
    ).toBeGreaterThan(0);
    expect(
      comparePosts(
        { ...base, date: '2020-01-01' },
        { ...base, date: '2021-01-01' }
      )
    ).toBeGreaterThan(0);
    expect(
      comparePosts({ ...base, title: 'A' }, { ...base, title: 'B' })
    ).toBeLessThan(0);
    expect(comparePosts(base, base)).toBe(0);
  });
});

describe('getPost', () => {
  it('finds a post by slug', () => {
    const post = getPost('fmri-cifti-task-decoding-study');
    expect(post?.title).toContain('fMRI');
  });

  it('returns undefined for unknown or unsafe slugs', () => {
    expect(getPost('no-such-post')).toBeUndefined();
    expect(getPost('../etc/passwd')).toBeUndefined();
    expect(getPost('UPPER')).toBeUndefined();
  });
});
