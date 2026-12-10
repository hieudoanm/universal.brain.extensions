import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../../services/backend';
import { useExperimentStore } from '../../stores/experimentStore';
import { useProjectStore } from '../../stores/projectStore';
import { experimentRecord, project } from '../../test/fixtures';
import { ReportsPage } from './ReportsPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
}));

const callMock = vi.mocked(engineCall);
const rec = experimentRecord();

function mockEngine() {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'experiments.list') return [rec];
    if (method === 'reports.list')
      return [
        {
          path: '/tmp/p1/reports/exp-1.md',
          name: 'exp-1.md',
          size_bytes: 2048,
        },
      ];
    if (method === 'reports.export')
      return { path: '/tmp/p1/reports/exp-1.html' };
    return undefined;
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useExperimentStore.setState({
    experiments: [],
    running: false,
    error: null,
    lastResult: null,
  });
});

describe('ReportsPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<ReportsPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('lists experiment records and generated reports', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ReportsPage />);
    expect(
      await screen.findByText('Experiment records (1)')
    ).toBeInTheDocument();
    expect(screen.getByText('Generated reports (1)')).toBeInTheDocument();
    expect(screen.getByText('exp-1.md')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Export markdown/ })
    ).toBeEnabled();
  });

  it('shows empty states', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockResolvedValue([]);
    render(<ReportsPage />);
    expect(
      await screen.findByText(
        'No experiments yet — run one in Experiment Studio.'
      )
    ).toBeInTheDocument();
    expect(screen.getByText('Nothing exported yet.')).toBeInTheDocument();
  });

  it('exports a record in the selected format and refreshes', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ReportsPage />);
    await screen.findByText('exp-1.md');
    await userEvent.selectOptions(screen.getByLabelText(/Format/), 'html');
    await userEvent.click(screen.getByRole('button', { name: /Export html/ }));
    expect(callMock).toHaveBeenCalledWith('reports.export', {
      project_root: '/tmp/p1',
      record_path: rec.record_path,
      format: 'html',
    });
    expect(
      await screen.findByText('Exported → /tmp/p1/reports/exp-1.html')
    ).toBeInTheDocument();
  });

  it('shows the export failure notice', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'experiments.list') return [rec];
      if (method === 'reports.list') return [];
      if (method === 'reports.export') throw new Error('no engine');
      return undefined;
    });
    render(<ReportsPage />);
    await userEvent.click(
      await screen.findByRole('button', { name: /Export markdown/ })
    );
    expect(
      await screen.findByText(/Export failed: Error: no engine/)
    ).toBeInTheDocument();
  });

  it('disables export for records without a record_path', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'experiments.list')
        return [experimentRecord({ record_path: undefined })];
      if (method === 'reports.list') return [];
      return undefined;
    });
    render(<ReportsPage />);
    expect(
      await screen.findByRole('button', { name: /Export markdown/ })
    ).toBeDisabled();
  });
});
