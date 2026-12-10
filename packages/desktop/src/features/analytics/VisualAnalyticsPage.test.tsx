import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../../services/backend';
import { useProjectStore } from '../../stores/projectStore';
import { useVisualizationStore } from '../../stores/visualizationStore';
import { embedding, project } from '../../test/fixtures';
import { VisualAnalyticsPage } from './VisualAnalyticsPage';

vi.mock('../../services/backend', () => ({
  engineCall: vi.fn(),
}));

vi.mock('plotly.js-dist-min', () => ({
  default: { react: vi.fn(), purge: vi.fn() },
}));

const callMock = vi.mocked(engineCall);
const emb = embedding('/tmp/p1/embeddings/a_pooled.npy');

function mockEngine(list: unknown[] = [emb]) {
  callMock.mockImplementation(async (method: string) => {
    if (method === 'embeddings.list') return list;
    if (method === 'analytics.pca')
      return {
        source: emb.path,
        input_shape: [10, 64],
        n_components: 3,
        coords: [
          [0, 0, 0],
          [1, 1, 1],
        ],
        explained_variance_ratio: [0.5, 0.3, 0.1],
        cum_explained_variance: 0.9,
      };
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
});

describe('VisualAnalyticsPage', () => {
  it('prompts to open a project when none is active', () => {
    render(<VisualAnalyticsPage />);
    expect(
      screen.getByText('Open or create a project from the Overview page first.')
    ).toBeInTheDocument();
  });

  it('shows the empty-embeddings hint', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine([]);
    render(<VisualAnalyticsPage />);
    expect(
      await screen.findByText(
        'No embeddings yet — run inference in Model Laboratory first.'
      )
    ).toBeInTheDocument();
  });

  it('lists embeddings and auto-runs PCA on the selected one', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine();
    render(<VisualAnalyticsPage />);
    expect(await screen.findByText('a_pooled.npy (10×64)')).toBeInTheDocument();
    await vi.waitFor(() =>
      expect(callMock).toHaveBeenCalledWith('analytics.pca', {
        path: emb.path,
        n_components: 3,
        n_clusters: 4,
        random_state: 0,
      })
    );
  });

  it('switches the selected embedding via the dropdown', async () => {
    const emb2 = embedding('/tmp/p1/embeddings/b_pooled.npy');
    useProjectStore.setState({ current: project() });
    mockEngine([emb, emb2]);
    render(<VisualAnalyticsPage />);
    const select = await screen.findByRole('combobox');
    await userEvent.selectOptions(select, emb2.path);
    expect(useVisualizationStore.getState().selectedEmbedding?.path).toBe(
      emb2.path
    );
  });

  it('renders the store error', async () => {
    useProjectStore.setState({ current: project() });
    mockEngine([]);
    render(<VisualAnalyticsPage />);
    await screen.findByText(
      'No embeddings yet — run inference in Model Laboratory first.'
    );
    useVisualizationStore.setState({
      error: 'Error: pca failed',
      loading: false,
    });
    expect(await screen.findByText('Error: pca failed')).toBeInTheDocument();
  });
});

it('renders the cluster chart for cluster analysis', async () => {
  useProjectStore.setState({ current: project() });
  mockEngine();
  useVisualizationStore.setState({
    embeddings: [emb],
    selectedEmbedding: emb,
    analysis: {
      method: 'cluster',
      result: {
        source: emb.path,
        input_shape: [10, 64],
        n_clusters: 2,
        labels: [0, 1],
        inertia: 1.5,
        cluster_sizes: { '0': 6, '1': 4 },
        silhouette: 0.42,
      },
    },
  });
  render(<VisualAnalyticsPage />);
  // ClusterChart builds a Plotly bar trace — mocked above; assert the
  // component mounted without crashing and purge was wired.
  const Plotly = (await import('plotly.js-dist-min')).default;
  expect(Plotly.react).toHaveBeenCalled();
  const calls = vi.mocked(Plotly.react).mock.calls;
  const traces = calls
    .map((c) => c[1] as { x: unknown[] }[])
    .find((t) => t?.[0]?.x?.includes('cluster 0'));
  expect(traces?.[0]?.x).toEqual(['cluster 0', 'cluster 1']);
});
