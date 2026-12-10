import type { MetadataRoute } from 'next';

export const dynamic = 'force-static';

const BASE =
  process.env.NODE_ENV === 'production' ? '/universal.brain.extensions' : '';

const DESCRIPTION =
  'Open-source extensions for Meta’s Universal Brain Model — desktop Studio, Python pipeline SDK/CLI, live EEG adapters and a shared scientific engine.';

const manifest = (): MetadataRoute.Manifest => ({
  name: 'Universal Brain Extensions',
  short_name: 'UBX',
  description: DESCRIPTION,
  start_url: `${BASE}/`,
  scope: `${BASE}/`,
  display: 'standalone',
  background_color: '#26262b',
  theme_color: '#0082fb',
  icons: [
    {
      src: `${BASE}/favicon.svg`,
      sizes: 'any',
      type: 'image/svg+xml',
      purpose: 'any',
    },
    {
      src: `${BASE}/apple-touch-icon.png`,
      sizes: '180x180',
      type: 'image/png',
      purpose: 'any',
    },
  ],
});

export default manifest;
