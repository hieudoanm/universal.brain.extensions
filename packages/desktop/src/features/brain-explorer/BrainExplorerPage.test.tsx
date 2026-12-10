import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../../services/backend';
import { useDatasetStore } from '../../stores/datasetStore';
import { useProjectStore } from '../../stores/projectStore';
import {
  project,
  recording,
  sensorData,
  surfaceData,
} from '../../test/fixtures';
import { BrainExplorerPage } from './BrainExplorerPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
}));

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="gl-canvas">{children}</div>
  ),
}));

vi.mock('@react-three/drei', () => ({
  OrbitControls: () => null,
}));

const callMock = vi.mocked(engineCall);
const rec = recording();

function mockEngine(sensors = sensorData()) {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'datasets.list_recordings') return [rec];
    if (method === 'brain.sensors') return sensors;
    if (method === 'brain.surfaces') return surfaceData();
    return undefined;
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useDatasetStore.setState({
    recordings: [],
    selected: null,
    info: null,
    previewChannels: [],
    preview: null,
    loading: false,
    error: null,
  });
});

describe('BrainExplorerPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<BrainExplorerPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('fetches sensors for the first recording and shows counts', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<BrainExplorerPage />);
    expect(
      await screen.findByText('2/3 sensors with position · head, m')
    ).toBeInTheDocument();
    expect(callMock).toHaveBeenCalledWith('brain.sensors', { path: rec.path });
    expect(await screen.findByTestId('gl-canvas')).toBeInTheDocument();
  });

  it('shows the empty state when there are no recordings', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockResolvedValue([]);
    render(<BrainExplorerPage />);
    expect(
      await screen.findByText(
        'Import a recording with digitized sensor positions first.'
      )
    ).toBeInTheDocument();
  });

  it('shows the no-positions overlay', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine(
      sensorData({
        n_with_position: 0,
        channels: sensorData().channels.map((c) => ({ ...c, position: null })),
      })
    );
    render(<BrainExplorerPage />);
    expect(
      await screen.findByText(
        'This recording has no digitized sensor positions.'
      )
    ).toBeInTheDocument();
  });

  it('surfaces sensor errors', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'datasets.list_recordings') return [rec];
      if (method === 'brain.sensors') throw new Error('no positions');
      return undefined;
    });
    render(<BrainExplorerPage />);
    expect(await screen.findByText('Error: no positions')).toBeInTheDocument();
  });

  it('fetches the cortex atlas once on toggle', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<BrainExplorerPage />);
    await screen.findByTestId('gl-canvas');
    const toggle = screen.getByRole('checkbox');
    await userEvent.click(toggle);
    expect(
      await screen.findByText(/Cortex \(loading atlas…\)|Cortex/)
    ).toBeInTheDocument();
    await vi.waitFor(() =>
      expect(callMock).toHaveBeenCalledWith('brain.surfaces', {
        mesh: 'fsaverage5',
      })
    );
    const surfacesCalls = callMock.mock.calls.filter(
      ([m]) => m === 'brain.surfaces'
    );
    expect(surfacesCalls).toHaveLength(1);
    await userEvent.click(toggle);
    expect(
      callMock.mock.calls.filter(([m]) => m === 'brain.surfaces')
    ).toHaveLength(1);
  });
});
