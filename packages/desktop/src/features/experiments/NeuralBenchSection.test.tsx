import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../../services/backend';
import { useBenchmarkStore } from '../../stores/benchmarkStore';
import { useProjectStore } from '../../stores/projectStore';
import { benchmarkInfo, benchmarkRun, project } from '../../test/fixtures';
import { NeuralBenchSection } from './NeuralBenchSection';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
}));

const callMock = vi.mocked(engineCall);
const run = benchmarkRun();

function mockEngine(info = benchmarkInfo()) {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'benchmarks.info') return info;
    if (method === 'benchmarks.list') return [run];
    if (method === 'benchmarks.run') return { id: 'br-2' };
    return undefined;
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  useProjectStore.setState({ projects: [], current: null, loading: false });
  useBenchmarkStore.setState({
    info: null,
    runs: [],
    running: false,
    error: null,
  });
});

describe('NeuralBenchSection', () => {
  it('renders nothing without a project', () => {
    const { container } = render(<NeuralBenchSection />);
    expect(container).toBeEmptyDOMElement();
  });

  it('shows the no-CUDA warning in debug mode', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<NeuralBenchSection />);
    expect(
      await screen.findByText('no CUDA — debug mode only')
    ).toBeInTheDocument();
    expect(screen.getByText('NeuralBench note')).toBeInTheDocument();
  });

  it('lists past runs', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<NeuralBenchSection />);
    expect(await screen.findByText('br-1')).toBeInTheDocument();
    expect(screen.getByText(/eeg · age · debug/)).toBeInTheDocument();
    expect(screen.getByText('3 results')).toBeInTheDocument();
  });

  it('keeps run disabled without tasks', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<NeuralBenchSection />);
    await screen.findByText('br-1');
    expect(
      screen.getByRole('button', { name: /Run benchmark/ })
    ).toBeDisabled();
  });

  it('runs a benchmark with parsed lists', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine(
      benchmarkInfo({
        hardware: {
          cuda_available: true,
          cuda_device_count: 1,
          cuda_names: ['RTX'],
        },
      })
    );
    render(<NeuralBenchSection />);
    await screen.findByText('CUDA: RTX');
    await userEvent.type(
      screen.getByPlaceholderText('age, memory'),
      'age, memory'
    );
    await userEvent.type(
      screen.getByPlaceholderText('universal-brain, atcnet'),
      'ub, atcnet'
    );
    await userEvent.click(screen.getByLabelText('debug (CPU)'));
    await userEvent.click(screen.getByLabelText('download datasets'));
    await userEvent.click(
      screen.getByRole('button', { name: /Run benchmark/ })
    );
    expect(callMock).toHaveBeenCalledWith('benchmarks.run', {
      project_root: '/tmp/p1',
      device: 'eeg',
      tasks: ['age', 'memory'],
      models: ['ub', 'atcnet'],
      debug: false,
      download: true,
    });
  });

  it('warns and disables full mode without CUDA', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<NeuralBenchSection />);
    await screen.findByText('br-1');
    await userEvent.type(screen.getByPlaceholderText('age, memory'), 'age');
    await userEvent.click(screen.getByLabelText('debug (CPU)'));
    expect(
      screen.getByText(
        'Full benchmarks need CUDA; enable debug mode or use a GPU machine.'
      )
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /Run benchmark/ })
    ).toBeDisabled();
  });

  it('shows the store error', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    useBenchmarkStore.setState({ error: 'Error: cuda missing' });
    render(<NeuralBenchSection />);
    expect(screen.getByText('Error: cuda missing')).toBeInTheDocument();
  });
});
