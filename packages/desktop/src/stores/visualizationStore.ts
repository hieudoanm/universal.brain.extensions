import { create } from 'zustand';
import type {
  AnalysisMethod,
  AnalysisResult,
  ClusterResult,
  EmbeddingFile,
  PcaResult,
  UmapResult,
} from '../types';
import { engineCall } from '../services/backend';
import { useProjectStore } from './projectStore';

interface VisualizationState {
  embeddings: EmbeddingFile[];
  selectedEmbedding: EmbeddingFile | null;
  method: AnalysisMethod;
  analysis: AnalysisResult | null;
  loading: boolean;
  error: string | null;
  refreshEmbeddings: () => Promise<void>;
  runAnalysis: (method: AnalysisMethod, path: string) => Promise<void>;
}

export const useVisualizationStore = create<VisualizationState>((set, get) => ({
  embeddings: [],
  selectedEmbedding: null,
  method: 'pca',
  analysis: null,
  loading: false,
  error: null,
  refreshEmbeddings: async () => {
    const project = useProjectStore.getState().current;
    if (!project) {
      set({ embeddings: [] });
      return;
    }
    set({ loading: true, error: null });
    try {
      const embeddings = await engineCall<EmbeddingFile[]>('embeddings.list', {
        project_root: project.root_path,
      });
      set({ embeddings, selectedEmbedding: embeddings[0] ?? null });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },
  runAnalysis: async (method, path) => {
    set({ method, loading: true, error: null, analysis: null });
    try {
      const methodName = `analytics.${method}`;
      const result = await engineCall<PcaResult | UmapResult | ClusterResult>(
        methodName,
        {
          path,
          n_components: 3,
          n_clusters: 4,
          random_state: 0,
        }
      );
      set({
        analysis: { method, result },
        selectedEmbedding:
          get().embeddings.find((e) => e.path === path) ?? null,
      });
    } catch (e) {
      set({ error: String(e) });
    } finally {
      set({ loading: false });
    }
  },
}));
