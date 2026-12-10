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

// Deterministic colour per tag so the same tag looks the same on every post.
export const tagBadgeClass = (tag: string) => {
  let h = 0;
  for (const ch of tag) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `badge badge-sm ${TAG_PALETTE[h % TAG_PALETTE.length]}`;
};
