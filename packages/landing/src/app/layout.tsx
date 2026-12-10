import type { Metadata } from 'next';
import { Inter } from 'next/font/google';
import type { FC, ReactNode } from 'react';
import Footer from '@/components/molecules/Footer';
import Navbar from '@/components/molecules/Navbar';
import './globals.css';

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('ubx-theme');if(!t){t='ubx-dark';}document.documentElement.setAttribute('data-theme',t);}catch(e){}})();`;

const inter = Inter({ subsets: ['latin'] });

const GITHUB = 'https://github.com/hieudoanm/universal.brain.extensions';
const BASE =
  process.env.NODE_ENV === 'production' ? '/universal.brain.extensions' : '';
// next/image with unoptimized does not apply basePath — mirror next.config.ts.
const LOGO =
  process.env.NODE_ENV === 'production'
    ? '/universal.brain.extensions/logo.svg'
    : '/logo.svg';

const NAV_LINKS = [
  { label: 'Blog', href: '/blog/' },
  { label: 'Docs', href: '/docs/' },
  { label: 'Downloads', href: '/downloads/' },
];

const DESCRIPTION =
  'Universal Brain Extensions — open-source extensions for Meta\u2019s Universal Brain Model: Studio, a local-first desktop workbench; Pipeline, a Python SDK and CLI; live EEG acquisition adapters (LSL, OpenBCI, BrainFlow); and the shared scientific engine.';

export const metadata: Metadata = {
  metadataBase: new URL(
    'https://hieudoanm.github.io/universal.brain.extensions/'
  ),
  title: {
    default: 'Universal Brain Extensions',
    template: '%s — Universal Brain Extensions',
  },
  description: DESCRIPTION,
  keywords: [
    'neuroscience',
    'eeg',
    'meg',
    'ieeg',
    'fmri',
    'fnirs',
    'brain',
    'research tools',
    'desktop app',
  ],
  authors: [{ name: 'Hieu Doan', url: 'https://hieudoanm.github.io' }],
  category: 'science',
  openGraph: {
    siteName: 'Universal Brain Extensions',
    type: 'website',
    title: 'Universal Brain Extensions',
    description: DESCRIPTION,
    url: 'https://hieudoanm.github.io/universal.brain.extensions/',
    images: ['/og.png'],
  },
  twitter: { card: 'summary_large_image', images: ['/og.png'] },
  icons: {
    icon: [
      { url: `${BASE}/favicon.ico`, sizes: 'any' },
      { url: `${BASE}/favicon.svg`, type: 'image/svg+xml' },
    ],
  },
};

const JSON_LD = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'WebSite',
      name: 'Universal Brain Extensions',
      url: 'https://hieudoanm.github.io/universal.brain.extensions/',
      description: DESCRIPTION,
    },
    {
      '@type': 'SoftwareApplication',
      name: 'Universal Brain Studio',
      applicationCategory: 'ScientificApplication',
      operatingSystem: 'macOS, Windows, Linux',
      description:
        'Open-source desktop workbench for neuroscience research — recordings, models, experiments and reports.',
      codeRepository: GITHUB,
      offers: { '@type': 'Offer', price: '0', priceCurrency: 'USD' },
    },
  ],
};

interface RootLayoutProps {
  children: ReactNode;
}

const RootLayout: FC<RootLayoutProps> = ({ children }) => (
  <html
    lang="en"
    data-theme="ubx-dark"
    suppressHydrationWarning
    className={`scroll-smooth antialiased motion-reduce:scroll-auto ${inter.className}`}>
    <body
      suppressHydrationWarning
      className="bg-base-100 text-base-content m-0 flex min-h-dvh flex-col leading-relaxed">
      <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(JSON_LD) }}
      />
      <Navbar
        name="Universal Brain Extensions"
        logoSrc={LOGO}
        links={NAV_LINKS}
        githubUrl={GITHUB}
      />
      {children}
      <Footer
        name="Universal Brain Extensions"
        tagline="Universal Brain Extensions · open source"
        githubUrl={GITHUB}
      />
    </body>
  </html>
);

export default RootLayout;
