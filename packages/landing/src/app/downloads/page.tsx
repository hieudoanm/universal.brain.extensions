import type { Metadata } from 'next';
import Link from 'next/link';
import type { FC } from 'react';
import {
  PiAppleLogo,
  PiDownloadSimple,
  PiGithubLogo,
  PiLinuxLogo,
  PiPackage,
  PiTerminal,
  PiWindowsLogo,
} from 'react-icons/pi';

import DownloadsTemplate from '@/components/templates/DownloadsTemplate';
import type { DownloadCell } from '@/components/templates/DownloadsTemplate';

export const metadata: Metadata = {
  title: 'Downloads',
  description:
    'Download Universal Brain Studio — the open-source desktop workbench extending Meta’s Universal Brain Model for neuroscience research — for macOS, Windows and Linux, or build it from source.',
  alternates: { canonical: '/downloads/' },
  openGraph: {
    title: 'Downloads — Universal Brain Extensions',
    description:
      'Download Universal Brain Studio for macOS, Windows and Linux, or build it from source.',
    url: '/downloads/',
  },
};

const REPO = 'https://github.com/hieudoanm/universal.brain.extensions';
const RELEASES = `${REPO}/releases/latest/download`;
const RELEASE_PAGE = `${REPO}/releases/latest`;
const WHEEL = (name: string) => `${RELEASES}/${name}-0.0.1-py3-none-any.whl`;
const INSTALL_SH = `git clone ${REPO} && ./scripts/setup.sh && ./scripts/install-local.sh`;
const PIP_INSTALL = `uv venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
uv pip install \\
  ${WHEEL('universal_brain_engine')} \\
  ${WHEEL('universal_brain_flow')}
# then: ubflow --help`;

const DESKTOP_X64: DownloadCell[] = [
  {
    name: 'macOS (Intel)',
    icon: PiAppleLogo,
    desc: 'Intel-based Macs.',
    assets: [
      { label: '.dmg', href: `${RELEASES}/ubx-macos-x86_64.dmg` },
      {
        label: '.app.zip',
        href: `${RELEASES}/ubx-macos-x86_64.app.zip`,
      },
    ],
  },
  {
    name: 'Windows',
    icon: PiWindowsLogo,
    desc: 'Windows 10/11, x86_64.',
    assets: [
      {
        label: 'installer (.exe)',
        href: `${RELEASES}/ubx-windows-x86_64-setup.exe`,
      },
      {
        label: '.msi',
        href: `${RELEASES}/ubx-windows-x86_64.msi`,
      },
    ],
  },
  {
    name: 'Linux',
    icon: PiLinuxLogo,
    desc: 'x86_64 GNU/Linux distributions.',
    assets: [
      {
        label: '.deb',
        href: `${RELEASES}/ubx-linux-x86_64.deb`,
      },
      {
        label: '.rpm',
        href: `${RELEASES}/ubx-linux-x86_64.rpm`,
      },
      {
        label: '.AppImage',
        href: `${RELEASES}/ubx-linux-x86_64.AppImage`,
      },
    ],
  },
];

const DESKTOP_ARM: DownloadCell[] = [
  {
    name: 'macOS (Apple Silicon)',
    icon: PiAppleLogo,
    desc: 'Apple Silicon Macs — M1 and later.',
    assets: [
      { label: '.dmg', href: `${RELEASES}/ubx-macos-aarch64.dmg` },
      {
        label: '.app.zip',
        href: `${RELEASES}/ubx-macos-aarch64.app.zip`,
      },
    ],
  },
  {
    name: 'Windows (ARM)',
    icon: PiWindowsLogo,
    desc: 'Windows 10/11 on ARM64.',
    assets: [
      {
        label: 'installer (.exe)',
        href: `${RELEASES}/ubx-windows-aarch64-setup.exe`,
      },
      {
        label: '.msi',
        href: `${RELEASES}/ubx-windows-aarch64.msi`,
      },
    ],
  },
  {
    name: 'Linux (ARM)',
    icon: PiLinuxLogo,
    desc: 'ARM64 GNU/Linux distributions.',
    assets: [
      {
        label: '.deb',
        href: `${RELEASES}/ubx-linux-aarch64.deb`,
      },
      {
        label: '.rpm',
        href: `${RELEASES}/ubx-linux-aarch64.rpm`,
      },
      {
        label: '.AppImage',
        href: `${RELEASES}/ubx-linux-aarch64.AppImage`,
      },
    ],
  },
];

const Downloads: FC = () => (
  <DownloadsTemplate
    title="Download Universal Brain Studio"
    tagline="A free, open-source desktop workbench for neuroscience research — recordings, models, experiments and reports in one local-first app."
    releaseUrl={RELEASE_PAGE}
    sections={[
      {
        icon: PiDownloadSimple,
        title: 'Desktop (x86_64)',
        cells: DESKTOP_X64,
        dropdown: true,
      },
      {
        icon: PiDownloadSimple,
        title: 'Desktop (ARM)',
        cells: DESKTOP_ARM,
        dropdown: true,
      },
    ]}
    panels={[
      {
        icon: PiTerminal,
        title: 'Build from source',
        content: (
          <>
            <p className="text-base-content/60 mb-4 text-sm">
              Requires Node 26, pnpm 12, Rust and{' '}
              <a
                href="https://docs.astral.sh/uv/"
                target="_blank"
                rel="noreferrer"
                className="link link-primary">
                uv
              </a>
              . The setup script installs JS and Python dependencies, then
              install-local.sh produces and installs the app:
            </p>
            <pre className="bg-base-300 mb-4 overflow-x-auto rounded-lg p-4 font-mono text-sm">
              <code>{INSTALL_SH}</code>
            </pre>
            <p className="text-base-content/60 text-sm">
              Individual package scripts live in <code>scripts/setup.sh</code>,{' '}
              <code>scripts/check.sh</code> and{' '}
              <code>scripts/install-local.sh</code> — see the{' '}
              <Link href="/docs/12-operations/" className="link link-primary">
                operations docs
              </Link>
              .
            </p>
          </>
        ),
      },
      {
        icon: PiPackage,
        title: 'Pipeline (SDK + CLI)',
        body: 'Run the same engine from Python or the shell — no desktop app required. Wheels ship on every release; install the engine wheel alongside flow (it is a dependency that is not on PyPI):',
        command: PIP_INSTALL,
      },
      {
        icon: PiPackage,
        title: 'Adapters (live EEG)',
        body: 'Live acquisition adapters for LSL, OpenBCI and BrainFlow boards — same release wheels:',
        command: `uv pip install \\
  ${WHEEL('universal_brain_adapter_brainflow')} \\
  ${WHEEL('universal_brain_adapter_openbci')} \\
  ${WHEEL('universal_brain_adapter_lsl')}`,
      },
      {
        icon: PiGithubLogo,
        title: 'Source code',
        body: 'Universal Brain Extensions is MIT licensed. Issues and pull requests are welcome.',
        command: REPO,
      },
    ]}
  />
);

export default Downloads;
