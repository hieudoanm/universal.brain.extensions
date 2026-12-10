import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  createProject,
  listProjects,
  openProjectDialog,
  restartWorker,
  systemStats,
  workerHealth,
} from '../../services/backend';
import { useApplicationStore } from '../../stores/applicationStore';
import { useProjectStore } from '../../stores/projectStore';
import { health, project, stats } from '../../test/fixtures';
import { OverviewPage } from './OverviewPage';

vi.mock('../../services/backend', () => ({
  listProjects: vi.fn(),
  createProject: vi.fn(),
  openProjectDialog: vi.fn(),
  workerHealth: vi.fn(),
  systemStats: vi.fn(),
  restartWorker: vi.fn(),
}));

const listMock = vi.mocked(listProjects);
const createMock = vi.mocked(createProject);
const dialogMock = vi.mocked(openProjectDialog);
const healthMock = vi.mocked(workerHealth);
const statsMock = vi.mocked(systemStats);
const restartMock = vi.mocked(restartWorker);

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useApplicationStore.setState({
    health: null,
    stats: null,
    sidebarCollapsed: false,
  });
  listMock.mockResolvedValue([]);
  healthMock.mockResolvedValue(health());
  statsMock.mockResolvedValue(stats());
  restartMock.mockResolvedValue(undefined);
});

describe('OverviewPage', () => {
  it('shows "No project open" and an empty project list', async () => {
    render(<OverviewPage />);
    expect(await screen.findByText('No project open')).toBeInTheDocument();
    expect(
      screen.getByText('No projects yet. Create one to get started.')
    ).toBeInTheDocument();
    expect(listMock).toHaveBeenCalledOnce();
  });

  it('renders projects and opens one on click', async () => {
    const p = project('a');
    listMock.mockResolvedValue([p]);
    render(<OverviewPage />);
    await userEvent.click(await screen.findByText(p.name));
    expect(useProjectStore.getState().current).toEqual(p);
  });

  it('creates a project through the dialog flow', async () => {
    const p = project('new');
    dialogMock.mockResolvedValue('/tmp/new');
    createMock.mockResolvedValue(p);
    listMock.mockResolvedValue([p]);
    render(<OverviewPage />);
    await userEvent.click(screen.getByText('New project'));
    await userEvent.type(screen.getByPlaceholderText('Project name'), 'new');
    await userEvent.click(screen.getByText('Choose folder & create'));
    expect(dialogMock).toHaveBeenCalledOnce();
    expect(createMock).toHaveBeenCalledWith('new', '/tmp/new');
    expect(await screen.findByText('Project: project new')).toBeInTheDocument();
  });

  it('does not create when the dialog is cancelled or name empty', async () => {
    dialogMock.mockResolvedValue(null);
    render(<OverviewPage />);
    await userEvent.click(screen.getByText('New project'));
    await userEvent.type(screen.getByPlaceholderText('Project name'), 'x');
    await userEvent.click(screen.getByText('Choose folder & create'));
    expect(createMock).not.toHaveBeenCalled();
  });

  it('restarts the engine', async () => {
    render(<OverviewPage />);
    await userEvent.click(screen.getByText('Restart engine'));
    expect(restartMock).toHaveBeenCalledOnce();
  });

  it('renders engine health detail, packages and stats', async () => {
    useApplicationStore.setState({
      health: health({
        detail: 'worker slow',
        packages: { numpy: '2.1.0', mne: null },
      }),
      stats: stats(),
    });
    render(<OverviewPage />);
    expect(screen.getByText('worker slow')).toBeInTheDocument();
    expect(screen.getByText('numpy')).toBeInTheDocument();
    expect(screen.getByText('missing')).toBeInTheDocument();
    expect(screen.getByText('GPU · RTX 4090')).toBeInTheDocument();
    expect(screen.getByText('1h 1m')).toBeInTheDocument();
  });

  it('shows fallbacks when health/stats are missing', () => {
    useApplicationStore.setState({ health: null, stats: null });
    render(<OverviewPage />);
    expect(screen.getByText('Collecting system stats…')).toBeInTheDocument();
    expect(screen.getByText('—')).toBeInTheDocument();
  });
});
