const CATEGORY_COLORS: Record<string, string> = {
  platform: 'badge-primary',
  methods: 'badge-secondary',
  modalities: 'badge-accent',
};

const TAG_PALETTE = [
  'badge-info',
  'badge-success',
  'badge-warning',
  'badge-error',
  'badge-accent',
];

export const categoryBadgeClass = (category: string) =>
  `badge badge-sm ${CATEGORY_COLORS[category] ?? 'badge-neutral'}`;

const PROVENANCE_LABELS: Record<string, string> = {
  real: 'real data',
  synthetic: 'synthetic data',
  simulated: 'simulated data',
  mixed: 'mixed data',
  none: 'no dataset',
};

const EXECUTION_LABELS: Record<string, string> = {
  actual: 'actual model inference',
  mock: 'mocked model',
  simulated: 'simulated execution',
  none: 'no model execution',
};

export const provenanceBadgeClass = () => 'badge badge-sm badge-outline';

// Human-readable provenance line, e.g. "synthetic data · simulated acquisition ·
// actual model inference". Returns undefined when no provenance is declared.
export const provenanceLabel = (post: {
  dataProvenance?: string;
  acquisition?: string;
  modelExecution?: string;
}): string | undefined => {
  const parts = [
    post.dataProvenance && PROVENANCE_LABELS[post.dataProvenance],
    post.acquisition && `${post.acquisition} acquisition`,
    post.modelExecution && EXECUTION_LABELS[post.modelExecution],
  ].filter(Boolean);
  return parts.length ? parts.join(' · ') : undefined;
};

// Deterministic colour per tag so the same tag looks the same on every post.
export const tagBadgeClass = (tag: string) => {
  let h = 0;
  for (const ch of tag) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `badge badge-sm ${TAG_PALETTE[h % TAG_PALETTE.length]}`;
};
