import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall, subscribeEngineEvents } from '../../services/backend';
import { useDatasetStore } from '../../stores/datasetStore';
import { useModelStore } from '../../stores/modelStore';
import { useProjectStore } from '../../stores/projectStore';
import type { EngineEvent, ModelCatalogue } from '../../types';
import { inferenceResult, project, recording } from '../../test/fixtures';
import { ModelLaboratoryPage } from './ModelLaboratoryPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
  subscribeEngineEvents: vi.fn(() => vi.fn()),
}));

const callMock = vi.mocked(engineCall);
const subMock = vi.mocked(subscribeEngineEvents);

const catalogue: ModelCatalogue = {
  models: [
    {
      id: 'tiny',
      name: 'Tiny Brain',
      family: 'UB',
      version: '1.0',
      architecture: 'vit',
      parameters_m: 10,
      token_dim: 64,
      modalities: ['meg'],
      license: 'MIT',
      hf_repo: 'org/tiny',
      docs_url: 'https://example.com',
      available: true,
    },
    {
      id: 'huge',
      name: 'Huge Brain',
      family: 'UB',
      version: null,
      architecture: 'vit',
      parameters_m: 1000,
      token_dim: 128,
      modalities: ['eeg'],
      license: 'CC-BY',
      hf_repo: null,
      docs_url: 'https://example.com',
      available: false,
      unavailable_reason: 'coming soon',
    },
  ],
  devices: ['meg', 'eeg'],
  license_note: 'MIT weights',
};

const rec = recording();

function mockEngine() {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'models.catalogue') return catalogue;
    if (method === 'models.status')
      return {
        models: {
          tiny: { repo: 'org/tiny', downloaded: true, size_bytes: 100 },
        },
      };
    if (method === 'datasets.list_recordings') return [rec];
    if (method === 'models.inference') return inferenceResult();
    return undefined;
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  subMock.mockReturnValue(vi.fn());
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
  useModelStore.setState({
    catalogue: null,
    status: {},
    downloads: {},
    inference: {
      running: false,
      jobId: null,
      stage: '',
      fraction: 0,
      detail: null,
      result: null,
      error: null,
    },
  });
});

describe('ModelLaboratoryPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<ModelLaboratoryPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('renders the catalogue with download state', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ModelLaboratoryPage />);
    expect(await screen.findByText('Tiny Brain')).toBeInTheDocument();
    expect(
      screen.getByText(
        'MIT weights · weights download from Hugging Face on first use'
      )
    ).toBeInTheDocument();
    expect(screen.getByText(/downloaded ·/)).toBeInTheDocument();
    expect(screen.getByText('coming soon')).toBeInTheDocument();
  });

  it('downloads a checkpoint', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'models.status') return { models: {} };
      if (method === 'datasets.list_recordings') return [];
      return catalogue;
    });
    render(<ModelLaboratoryPage />);
    await userEvent.click(
      await screen.findByRole('button', { name: /Download/ })
    );
    expect(callMock).toHaveBeenCalledWith(
      'models.download',
      expect.objectContaining({ size: 'tiny' })
    );
  });

  it('auto-selects the first recording and runs inference', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ModelLaboratoryPage />);
    const btn = await screen.findByRole('button', {
      name: /Extract embeddings/,
    });
    await userEvent.click(btn);
    expect(callMock).toHaveBeenCalledWith(
      'models.inference',
      expect.objectContaining({
        recording_path: rec.path,
        size: 'tiny',
        device: 'meg',
        duration: 8,
        max_windows: 16,
      })
    );
    expect(await screen.findByText('(4, 16, 64)')).toBeInTheDocument();
    expect(screen.getByText('cpu')).toBeInTheDocument();
  });

  it('disables inference until the checkpoint is downloaded', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'models.status') return { models: {} };
      if (method === 'datasets.list_recordings') return [rec];
      return catalogue;
    });
    render(<ModelLaboratoryPage />);
    expect(
      await screen.findByText('Download the tiny checkpoint above first.')
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Extract embeddings/ })
    ).toBeDisabled();
  });

  it('shows progress and error states', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    useModelStore.setState({
      inference: {
        running: true,
        jobId: null,
        stage: 'embed',
        fraction: 0.5,
        detail: 'half',
        result: null,
        error: null,
      },
    });
    render(<ModelLaboratoryPage />);
    expect(await screen.findByText('embed — half')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Running…/ })
    ).toBeInTheDocument();
  });

  it('streams inference progress events into the store', async () => {
    useProjectStore.setState({ current: project() });
    let handler: ((e: EngineEvent) => void) | undefined;
    subMock.mockImplementation((cb) => {
      handler = cb;
      return vi.fn();
    });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'models.catalogue') return catalogue;
      if (method === 'models.status')
        return {
          models: { tiny: { repo: 'r', downloaded: true, size_bytes: 1 } },
        };
      if (method === 'datasets.list_recordings') return [rec];
      if (method === 'models.inference') {
        handler?.({
          type: 'models.inference.progress',
          data: { stage: 'pool', fraction: 0.9, detail: null },
        });
        return inferenceResult();
      }
      return undefined;
    });
    render(<ModelLaboratoryPage />);
    await userEvent.click(
      await screen.findByRole('button', { name: /Extract embeddings/ })
    );
    expect(useModelStore.getState().inference.result).not.toBeNull();
  });
});
