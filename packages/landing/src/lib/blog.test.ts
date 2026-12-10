import { describe, expect, it } from 'vitest';

import { getPost, getPosts } from './blog';

describe('getPosts', () => {
  const posts = getPosts();

  it('loads the study and extensions posts in order', () => {
    expect(posts).toHaveLength(6);
    expect(posts.map((p) => p.slug)).toEqual([
      'eeg-sleep-staging-study',
      'meg-typing-decoding-study',
      'ieeg-seizure-detection-study',
      'fmri-cifti-task-decoding-study',
      'fnirs-motor-imagery-study',
      'universal-brain-extensions',
    ]);
  });

  it('parses frontmatter into meta fields', () => {
    const eeg = posts[0];
    expect(eeg.title).toContain('sleep');
    expect(eeg.description).toBeTruthy();
    expect(eeg.date).toBe('2026-02-10');
    expect(eeg.tags).toEqual(['eeg', 'sleep', 'clinical']);
    expect(eeg.order).toBe(1);
  });

  it('renders markdown to html with heading ids', () => {
    const post = posts[0];
    expect(post.html).toContain('<h2 id=');
    expect(post.html).toContain('run_inference(');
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
