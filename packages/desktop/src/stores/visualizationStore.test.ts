import { beforeEach, describe, expect, it, vi } from 'vitest';
import { engineCall } from '../services/backend';
import { useProjectStore } from './projectStore';
import { useVisualizationStore } from './visualizationStore';
import type { EmbeddingFile, PcaResult } from '../types';

vi.mock('../services/backend', () => ({
  engineCall: vi.fn(),
}));

const callMock = vi.mocked(engineCall);

const project = {
  id: 'p1',
  name: 'proj',
  root_path: '/tmp/proj',
  created_at: '2026-01-01',
  modified_at: '2026-01-01',
  description: null,
};

const emb = (path: string): EmbeddingFile => ({
  path,
  name: path.split('/').pop() ?? path,
  shape: [10, 64],
  size_bytes: 100,
  tokens_path: null,
});

const pca: PcaResult = {
  source: '/e.npy',
  input_shape: [10, 64],
  n_components: 3,
  coords: [[0, 0, 0]],
  explained_variance_ratio: [0.5, 0.3, 0.1],
  cum_explained_variance: 0.9,
};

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

describe('visualizationStore.refreshEmbeddings', () => {
  it('clears embeddings without a project', async () => {
    useVisualizationStore.setState({ embeddings: [emb('/a.npy')] });
    await useVisualizationStore.getState().refreshEmbeddings();
    expect(useVisualizationStore.getState().embeddings).toEqual([]);
  });

  it('loads embeddings and selects the first', async () => {
    useProjectStore.setState({ current: project });
    const list = [emb('/a.npy'), emb('/b.npy')];
    callMock.mockResolvedValue(list);
    await useVisualizationStore.getState().refreshEmbeddings();
    const s = useVisualizationStore.getState();
    expect(s.embeddings).toEqual(list);
    expect(s.selectedEmbedding).toEqual(list[0]);
    expect(s.loading).toBe(false);
  });

  it('selects null when the list is empty', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockResolvedValue([]);
    await useVisualizationStore.getState().refreshEmbeddings();
    expect(useVisualizationStore.getState().selectedEmbedding).toBeNull();
  });

  it('stores the error on failure', async () => {
    useProjectStore.setState({ current: project });
    callMock.mockRejectedValue(new Error('no embeddings'));
    await useVisualizationStore.getState().refreshEmbeddings();
    expect(useVisualizationStore.getState().error).toBe('Error: no embeddings');
    expect(useVisualizationStore.getState().loading).toBe(false);
  });
});

describe('visualizationStore.runAnalysis', () => {
  it('stores pca and selects the matching embedding', async () => {
    useVisualizationStore.setState({
      embeddings: [emb('/a.npy'), emb('/b.npy')],
    });
    callMock.mockResolvedValue(pca);
    await useVisualizationStore.getState().runAnalysis('pca', '/b.npy');
    const s = useVisualizationStore.getState();
    expect(callMock).toHaveBeenCalledWith('analytics.pca', {
      path: '/b.npy',
      n_components: 3,
      n_clusters: 4,
      random_state: 0,
    });
    expect(s.analysis).toEqual({ method: 'pca', result: pca });
    expect(s.selectedEmbedding?.path).toBe('/b.npy');
  });

  it('clears selectedEmbedding when path is unknown', async () => {
    useVisualizationStore.setState({ embeddings: [emb('/a.npy')] });
    callMock.mockResolvedValue(pca);
    await useVisualizationStore.getState().runAnalysis('pca', '/missing.npy');
    expect(useVisualizationStore.getState().selectedEmbedding).toBeNull();
  });

  it('stores the error on failure', async () => {
    callMock.mockRejectedValue(new Error('pca failed'));
    await useVisualizationStore.getState().runAnalysis('pca', '/a.npy');
    const s = useVisualizationStore.getState();
    expect(s.error).toBe('Error: pca failed');
    expect(s.analysis).toBeNull();
    expect(s.loading).toBe(false);
  });
});
