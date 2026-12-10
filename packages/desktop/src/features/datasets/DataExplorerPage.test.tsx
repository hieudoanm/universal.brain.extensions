import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  engineCall,
  pickRecordingFile,
  readBinaryFile,
} from '../../services/backend';
import { useDatasetStore } from '../../stores/datasetStore';
import { useProjectStore } from '../../stores/projectStore';
import {
  previewMeta,
  project,
  recording,
  recordingInfo,
} from '../../test/fixtures';
import { DataExplorerPage } from './DataExplorerPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
  pickRecordingFile: vi.fn(),
  readBinaryFile: vi.fn(),
}));

vi.mock('../../services/npy', () => ({
  parseNpy: vi.fn(() => ({ data: new Float32Array(200) })),
}));

vi.mock('plotly.js-dist-min', () => ({
  default: { react: vi.fn(), purge: vi.fn() },
}));

const callMock = vi.mocked(engineCall);
const pickMock = vi.mocked(pickRecordingFile);
const binMock = vi.mocked(readBinaryFile);

const rec = recording();
const info = recordingInfo();

function mockEngine(overrides: Record<string, unknown> = {}) {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'datasets.list_recordings') return [rec];
    if (method === 'datasets.inspect') return info;
    if (method === 'datasets.preview') return previewMeta();
    return overrides[method];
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

describe('DataExplorerPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<DataExplorerPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('lists recordings and shows the empty state', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockResolvedValue([]);
    render(<DataExplorerPage />);
    expect(await screen.findByText(/No recordings yet/)).toBeInTheDocument();
  });

  it('selects a recording and renders the info panel', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<DataExplorerPage />);
    await userEvent.click(await screen.findByText('a_raw.fif'));
    expect(
      await screen.findByText('FIF · 1000 Hz · 3 channels · 1.0 s · 2.0 KB')
    ).toBeInTheDocument();
    expect(screen.getByText('eeg:3')).toBeInTheDocument();
    expect(screen.getAllByText('bad1').length).toBeGreaterThan(0);
    expect(screen.getByText('0.1–100 Hz')).toBeInTheDocument();
  });

  it('toggles preview channels', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<DataExplorerPage />);
    await userEvent.click(await screen.findByText('a_raw.fif'));
    const box = await screen.findByRole('checkbox', { name: 'Fp1' });
    expect(box).toBeChecked();
    await userEvent.click(box);
    expect(box).not.toBeChecked();
    expect(useDatasetStore.getState().previewChannels).toEqual(['Fp2', 'bad1']);
  });

  it('runs the preview and renders the trace', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    binMock.mockResolvedValue(new ArrayBuffer(8));
    render(<DataExplorerPage />);
    await userEvent.click(await screen.findByText('a_raw.fif'));
    await userEvent.click(
      await screen.findByRole('button', { name: /Preview/ })
    );
    expect(
      await screen.findByRole('button', { name: /Refresh preview/ })
    ).toBeInTheDocument();
    expect(callMock).toHaveBeenCalledWith('datasets.preview', {
      path: rec.path,
      channel_names: ['Fp1', 'Fp2', 'bad1'],
      max_samples: 4000,
    });
  });

  it('shows the scalar-CIFTI notice instead of a channel picker', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'datasets.list_recordings') return [rec];
      if (method === 'datasets.inspect')
        return recordingInfo({
          kind: 'cifti-scalar',
          channel_names: [],
          n_channels: 0,
        });
      return undefined;
    });
    render(<DataExplorerPage />);
    await userEvent.click(await screen.findByText('a_raw.fif'));
    expect(
      await screen.findByText('Scalar CIFTI map — no timeseries to preview.')
    ).toBeInTheDocument();
  });

  it('renders the store error', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'datasets.list_recordings') throw new Error('bad file');
      return undefined;
    });
    render(<DataExplorerPage />);
    expect(await screen.findByText('Error: bad file')).toBeInTheDocument();
  });

  it('import button triggers the pick+import flow', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    pickMock.mockResolvedValue('/data/new.fif');
    render(<DataExplorerPage />);
    await userEvent.click(await screen.findByTitle('Import recording'));
    expect(pickMock).toHaveBeenCalledOnce();
    expect(callMock).toHaveBeenCalledWith('datasets.import_file', {
      project_root: '/tmp/p1',
      source_path: '/data/new.fif',
    });
  });
});
