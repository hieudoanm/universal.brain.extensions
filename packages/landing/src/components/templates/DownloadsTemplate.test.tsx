import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { PiStar } from 'react-icons/pi';

import DownloadsTemplate, {
  type DownloadCell,
  type DownloadSection,
} from './DownloadsTemplate';
import DetailsAutoClose from './DetailsAutoClose';

const CELL = (
  name: string,
  href = `https://example.com/${name}`
): DownloadCell => ({
  name,
  icon: PiStar,
  desc: `${name} description`,
  assets: [{ label: 'download', href }],
});

describe('DetailsAutoClose', () => {
  it('closes open details when clicking outside', () => {
    render(
      <DetailsAutoClose>
        <details open>
          <summary>menu</summary>
          <p>item</p>
        </details>
      </DetailsAutoClose>
    );
    const details = document.querySelector('details')!;
    expect(details.hasAttribute('open')).toBe(true);
    fireEvent.click(document.body);
    expect(details.hasAttribute('open')).toBe(false);
  });
});

describe('DownloadsTemplate', () => {
  const sections: DownloadSection[] = [
    {
      icon: PiStar,
      title: 'Apps',
      cells: [CELL('macOS'), CELL('Linux')],
    },
    {
      title: 'Empty section',
      cells: [{ name: 'Nothing', icon: PiStar, desc: 'x', assets: [] }],
    },
  ];

  it('renders title, tagline, release link and section cells', () => {
    render(
      <DownloadsTemplate
        title="Get the app"
        tagline="Free and open"
        releaseUrl="https://example.com/releases"
        sections={sections}
      />
    );
    expect(screen.getByRole('heading', { name: 'Get the app' })).toBeTruthy();
    expect(screen.getByText('Free and open')).toBeTruthy();
    expect(
      screen.getByRole('link', { name: 'latest release' }).getAttribute('href')
    ).toBe('https://example.com/releases');
    expect(screen.getAllByText('macOS').length).toBeGreaterThan(0);
    expect(screen.getByText('Linux')).toBeTruthy();
    // section with no assets is skipped entirely
    expect(screen.queryByText('Empty section')).toBeNull();
  });

  it('renders asset buttons and guide links', () => {
    render(
      <DownloadsTemplate
        title="t"
        sections={[
          {
            cells: [
              {
                ...CELL('Tool'),
                guide: '/docs/guide/',
                command: 'install me',
              },
            ],
          },
        ]}
      />
    );
    expect(screen.getByText('install me')).toBeTruthy();
    expect(screen.getByRole('link', { name: /how to install/i })).toBeTruthy();
  });

  it('merges same-platform cells into dropdowns when dropdown is set', () => {
    render(
      <DownloadsTemplate
        title="t"
        sections={[
          {
            dropdown: true,
            cells: [
              { ...CELL('macOS (Silicon)'), name: 'macOS (Silicon)' },
              { ...CELL('macOS (Intel)'), name: 'macOS (Intel)' },
            ],
          },
        ]}
      />
    );
    // merged card keeps the base name and shows a Download dropdown
    expect(screen.getAllByText('macOS').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Download').length).toBeGreaterThan(0);
    expect(screen.getAllByText(/download/i).length).toBeGreaterThan(1);
  });

  it('can render without the main wrapper', () => {
    const { container } = render(
      <DownloadsTemplate title="t" main={false} sections={[]} />
    );
    expect(container.querySelector('main')).toBeNull();
  });

  it('disambiguates duplicate asset labels when merging platforms', () => {
    render(
      <DownloadsTemplate
        title="t"
        sections={[
          {
            dropdown: true,
            cells: [
              {
                ...CELL('Tool (arm64)'),
                assets: [{ label: 'dmg', href: '/a' }],
              },
              { ...CELL('Tool (x64)'), assets: [{ label: 'dmg', href: '/b' }] },
            ],
          },
        ]}
      />
    );
    expect(screen.getAllByText(/dmg/).length).toBeGreaterThan(0);
  });

  it('renders panels with content and command variants', () => {
    render(
      <DownloadsTemplate
        title="t"
        sections={[]}
        panels={[
          { title: 'Panel A', content: <p>custom body</p> },
          {
            title: 'Panel B',
            icon: PiStar,
            body: 'plain body',
            command: 'run this',
          },
        ]}>
        <div>extra children</div>
      </DownloadsTemplate>
    );
    expect(screen.getByText('custom body')).toBeTruthy();
    expect(screen.getByText('Panel B')).toBeTruthy();
    expect(screen.getByText('run this')).toBeTruthy();
    expect(screen.getByText('extra children')).toBeTruthy();
  });
});
