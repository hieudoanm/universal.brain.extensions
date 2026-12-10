import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  restartWorker,
  subscribeEngineEvents,
  systemStats,
  workerHealth,
} from '../services/backend';
import { useApplicationStore } from '../stores/applicationStore';
import { useJobStore } from '../stores/jobStore';
import type { EngineEvent, Job } from '../types';
import { Shell } from './Shell';

vi.mock('../services/backend', () => ({
  subscribeEngineEvents: vi.fn(() => vi.fn()),
  workerHealth: vi.fn(),
  systemStats: vi.fn(),
  restartWorker: vi.fn(),
}));

// Pages are covered by their own suites — stub them here.
vi.mock('../features/overview/OverviewPage', () => ({
  OverviewPage: () => <div>overview-page</div>,
}));
vi.mock('../features/datasets/DataExplorerPage', () => ({
  DataExplorerPage: () => <div>data-page</div>,
}));
vi.mock('../features/brain-explorer/BrainExplorerPage', () => ({
  BrainExplorerPage: () => <div>brain-page</div>,
}));
vi.mock('../features/models/ModelLaboratoryPage', () => ({
  ModelLaboratoryPage: () => <div>models-page</div>,
}));
vi.mock('../features/experiments/ExperimentStudioPage', () => ({
  ExperimentStudioPage: () => <div>experiments-page</div>,
}));
vi.mock('../features/analytics/VisualAnalyticsPage', () => ({
  VisualAnalyticsPage: () => <div>analytics-page</div>,
}));
vi.mock('../features/reports/ReportsPage', () => ({
  ReportsPage: () => <div>reports-page</div>,
}));

const subMock = vi.mocked(subscribeEngineEvents);
const healthMock = vi.mocked(workerHealth);
const statsMock = vi.mocked(systemStats);
const restartMock = vi.mocked(restartWorker);

function renderAt(path = '/') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Shell />
    </MemoryRouter>
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  subMock.mockReturnValue(vi.fn());
  healthMock.mockResolvedValue({
    status: 'ready',
    python_version: '3.13',
    packages: {},
    detail: null,
  });
  statsMock.mockResolvedValue({
    cpu_percent: 1,
    memory_used_bytes: 1,
    memory_total_bytes: 2,
    gpu: [],
    disk_used_bytes: 1,
    disk_total_bytes: 2,
    uptime_seconds: 60,
  });
  restartMock.mockResolvedValue(undefined);
  useApplicationStore.setState({
    health: null,
    stats: null,
    sidebarCollapsed: false,
  });
  useJobStore.setState({ jobs: {} });
});

describe('Shell', () => {
  it('renders the overview route and polls health/stats', async () => {
    renderAt('/');
    expect(screen.getByText('overview-page')).toBeInTheDocument();
    await vi.waitFor(() => expect(healthMock).toHaveBeenCalled());
    expect(statsMock).toHaveBeenCalled();
  });

  it('navigates when a sidebar item is clicked', async () => {
    renderAt('/');
    await userEvent.click(screen.getByText('Model Laboratory'));
    expect(screen.getByText('models-page')).toBeInTheDocument();
  });

  it('redirects unknown routes to overview', async () => {
    renderAt('/nope');
    expect(await screen.findByText('overview-page')).toBeInTheDocument();
  });

  it('toggles the sidebar', async () => {
    renderAt('/');
    await userEvent.click(screen.getByTitle('Collapse sidebar'));
    expect(useApplicationStore.getState().sidebarCollapsed).toBe(true);
    expect(screen.getByTitle('Expand sidebar')).toBeInTheDocument();
  });

  it('opens the command palette with Ctrl+K and navigates', async () => {
    renderAt('/');
    await userEvent.keyboard('{Control>}k{/Control}');
    expect(screen.getByPlaceholderText('Type a command…')).toBeInTheDocument();
    await userEvent.type(
      screen.getByPlaceholderText('Type a command…'),
      'reports'
    );
    await userEvent.keyboard('{Enter}');
    expect(screen.getByText('reports-page')).toBeInTheDocument();
  });

  it('routes engine job.state events into the job store', async () => {
    let handler: ((e: EngineEvent) => void) | undefined;
    subMock.mockImplementation((cb) => {
      handler = cb;
      return vi.fn();
    });
    const job: Job = {
      id: 'j1',
      kind: 'datasets.preview',
      label: 'preview',
      state: 'running',
      progress: 0.2,
      detail: null,
      started_at: null,
      finished_at: null,
      error: null,
    };
    useJobStore.setState({ jobs: { j1: job } });
    renderAt('/');
    handler?.({
      job_id: 'j1',
      type: 'job.state',
      data: { state: 'completed', progress: 1, detail: 'done' },
    });
    expect(useJobStore.getState().jobs.j1.state).toBe('completed');
    expect(useJobStore.getState().jobs.j1.detail).toBe('done');
  });

  it('ignores engine events without a job_id', () => {
    let handler: ((e: EngineEvent) => void) | undefined;
    subMock.mockImplementation((cb) => {
      handler = cb;
      return vi.fn();
    });
    renderAt('/');
    handler?.({ type: 'job.state', data: { state: 'completed' } });
    expect(Object.keys(useJobStore.getState().jobs)).toHaveLength(0);
  });
});
