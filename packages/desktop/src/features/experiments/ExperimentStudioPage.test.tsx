import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../../services/backend';
import { useExperimentStore } from '../../stores/experimentStore';
import { useProjectStore } from '../../stores/projectStore';
import { useVisualizationStore } from '../../stores/visualizationStore';
import { embedding, experimentRecord, project } from '../../test/fixtures';
import { ExperimentStudioPage } from './ExperimentStudioPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
}));

const callMock = vi.mocked(engineCall);

const emb = embedding('/tmp/p1/embeddings/a_pooled.npy');
const rec = experimentRecord();

function mockEngine() {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'embeddings.list') return [emb];
    if (method === 'experiments.list') return [rec];
    if (method === 'experiments.run') return experimentRecord({ id: 'exp-2' });
    if (method === 'benchmarks.info')
      return {
        devices: ['eeg'],
        all_devices: ['eeg'],
        tasks: ['age'],
        models: [],
        suites: [],
        benchmark_versions: {},
        fm_models: [],
        hardware: {
          cuda_available: false,
          cuda_device_count: 0,
          cuda_names: [],
        },
        note: 'nb',
      };
    if (method === 'benchmarks.list') return [];
    return undefined;
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useVisualizationStore.setState({
    embeddings: [],
    selectedEmbedding: null,
    method: 'pca',
    analysis: null,
    loading: false,
    error: null,
  });
  useExperimentStore.setState({
    experiments: [],
    running: false,
    error: null,
    lastResult: null,
  });
});

describe('ExperimentStudioPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<ExperimentStudioPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('renders the form, embedding options and history', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ExperimentStudioPage />);
    expect(await screen.findByText('a_pooled.npy (10×64)')).toBeInTheDocument();
    expect(screen.getByText('Saved experiments (1)')).toBeInTheDocument();
    expect(screen.getByText('exp-1')).toBeInTheDocument();
    // events label source → include-codes field visible by default
    expect(screen.getByPlaceholderText('1, 2')).toBeInTheDocument();
  });

  it('shows group input only for the group split and codes only for events', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ExperimentStudioPage />);
    await screen.findByText('a_pooled.npy (10×64)');
    // switch label source to synthetic → codes field disappears
    await userEvent.selectOptions(screen.getByLabelText(/Labels/), 'synthetic');
    expect(screen.queryByPlaceholderText('1, 2')).not.toBeInTheDocument();
    // switch split to group → groups field appears
    await userEvent.selectOptions(
      screen.getByLabelText(/Split strategy/),
      'group'
    );
    expect(screen.getByPlaceholderText(/sub-01/)).toBeInTheDocument();
  });

  it('runs an experiment with parsed params', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ExperimentStudioPage />);
    await userEvent.click(
      await screen.findByRole('button', { name: /Run experiment/ })
    );
    expect(callMock).toHaveBeenCalledWith('experiments.run', {
      project_root: '/tmp/p1',
      embedding_path: emb.path,
      model: 'logistic_regression',
      split: 'block',
      test_size: 0.25,
      seed: 0,
      label_source: 'events',
      event_policy: 'majority_overlap',
      include_codes: [],
      groups: undefined,
      cv_folds: 0,
    });
    expect(await screen.findByText('Result · exp-2')).toBeInTheDocument();
    expect(screen.getByText('7 train / 2 test')).toBeInTheDocument();
    expect(screen.getByText(/small test set/)).toBeInTheDocument();
  });

  it('parses include codes and groups inputs', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ExperimentStudioPage />);
    await userEvent.type(
      await screen.findByPlaceholderText('1, 2'),
      '1, 2,, 3'
    );
    await userEvent.selectOptions(
      screen.getByLabelText(/Split strategy/),
      'group'
    );
    await userEvent.type(screen.getByPlaceholderText(/sub-01/), 's1, s1, s2');
    await userEvent.click(
      screen.getByRole('button', { name: /Run experiment/ })
    );
    expect(callMock).toHaveBeenCalledWith(
      'experiments.run',
      expect.objectContaining({
        include_codes: ['1', '2', '3'],
        groups: ['s1', 's1', 's2'],
      })
    );
  });

  it('shows the store error and disables run without embeddings', async () => {
    useProjectStore.setState({ current: project() });
    callMock.mockImplementation(async (method: string) => {
      if (method === 'embeddings.list') return [];
      if (method === 'experiments.list') return [];
      if (method === 'benchmarks.info') throw new Error('nb missing');
      if (method === 'benchmarks.list') return [];
      return undefined;
    });
    useExperimentStore.setState({ error: 'Error: split failed' });
    render(<ExperimentStudioPage />);
    expect(screen.getByText('Error: split failed')).toBeInTheDocument();
    expect(
      screen.getByText(
        'No embeddings — run inference in Model Laboratory first.'
      )
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Run experiment/ })
    ).toBeDisabled();
  });

  it('clicking a history entry loads it as lastResult', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<ExperimentStudioPage />);
    await userEvent.click(await screen.findByText('exp-1'));
    expect(useExperimentStore.getState().lastResult?.id).toBe('exp-1');
    expect(await screen.findByText('Result · exp-1')).toBeInTheDocument();
  });
});

it('renders compare section and runs a comparison', async () => {
  useProjectStore.setState({ current: project() });
  mockEngine();
  callMock.mockImplementation(async (method: string) => {
    if (method === 'experiments.list')
      return [
        experimentRecord({ id: 'exp-a', model: 'svc' }),
        experimentRecord({ id: 'exp-b', model: 'rf' }),
      ];
    if (method === 'embeddings.list') return [emb];
    if (method === 'benchmarks.info')
      return {
        devices: ['eeg'],
        all_devices: ['eeg'],
        tasks: ['age'],
        models: [],
        suites: [],
        benchmark_versions: {},
        fm_models: [],
        hardware: {
          cuda_available: false,
          cuda_device_count: 0,
          cuda_names: [],
        },
        note: 'nb',
      };
    if (method === 'benchmarks.list') return [];
    return undefined;
  });
  render(<ExperimentStudioPage />);
  await screen.findByText('Compare experiments');
  const selects = await vi.waitFor(() => {
    const found = screen
      .getAllByRole('combobox')
      .filter((el) =>
        Array.from(el.querySelectorAll('option')).some(
          (o) => o.value === 'exp-a'
        )
      );
    expect(found.length).toBe(2);
    return found;
  });
  const [baseline, candidate] = selects;
  await userEvent.selectOptions(baseline, 'exp-a');
  await userEvent.selectOptions(candidate, 'exp-b');
  await userEvent.click(screen.getByRole('button', { name: 'Compare' }));
  await vi.waitFor(() =>
    expect(callMock).toHaveBeenCalledWith(
      'experiments.compare',
      expect.objectContaining({ a: 'exp-a', b: 'exp-b' })
    )
  );
});

it('renders compare result table when compareResult is set', async () => {
  useProjectStore.setState({ current: project() });
  mockEngine();
  callMock.mockImplementation(async (method: string) => {
    if (method === 'experiments.list')
      return [
        experimentRecord({ id: 'exp-a', model: 'svc' }),
        experimentRecord({ id: 'exp-b', model: 'rf' }),
      ];
    if (method === 'embeddings.list') return [emb];
    if (method === 'benchmarks.info')
      return {
        devices: ['eeg'],
        all_devices: ['eeg'],
        tasks: ['age'],
        models: [],
        suites: [],
        benchmark_versions: {},
        fm_models: [],
        hardware: {
          cuda_available: false,
          cuda_device_count: 0,
          cuda_names: [],
        },
        note: 'nb',
      };
    if (method === 'benchmarks.list') return [];
    return undefined;
  });
  useExperimentStore.setState({
    compareResult: {
      a: { id: 'exp-a' },
      b: { id: 'exp-b' },
      metrics: { accuracy: { a: 0.9, b: 0.8, delta: -0.1 } },
    } as never,
  });
  render(<ExperimentStudioPage />);
  expect(await screen.findByText('accuracy')).toBeInTheDocument();
  expect(screen.getAllByText('exp-a').length).toBeGreaterThan(0);
});
