import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';
import type { Data, Layout } from 'plotly.js-dist-min';
import type {
  AnalysisMethod,
  ClusterResult,
  PcaResult,
  TsneResult,
  UmapResult
} from '../../types';
import { useProjectStore } from '../../stores/projectStore';
import { useVisualizationStore } from '../../stores/visualizationStore';

const METHODS: { id: AnalysisMethod; label: string }[] = [
  { id: 'pca', label: 'PCA' },
  { id: 'umap', label: 'UMAP' },
  { id: 'tsne', label: 't-SNE' },
  { id: 'cluster', label: 'Clusters' }
];

export function VisualAnalyticsPage() {
  const project = useProjectStore((s) => s.current);
  const embeddings = useVisualizationStore((s) => s.embeddings);
  const selected = useVisualizationStore((s) => s.selectedEmbedding);
  const method = useVisualizationStore((s) => s.method);
  const analysis = useVisualizationStore((s) => s.analysis);
  const loading = useVisualizationStore((s) => s.loading);
  const error = useVisualizationStore((s) => s.error);
  const refreshEmbeddings = useVisualizationStore((s) => s.refreshEmbeddings);
  const runAnalysis = useVisualizationStore((s) => s.runAnalysis);

  useEffect(() => {
    void refreshEmbeddings();
  }, [project?.id, refreshEmbeddings]);

  useEffect(() => {
    if (selected) void runAnalysis(method, selected.path);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected?.path, method]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Visual Analytics</h1>
          <p className="mt-1 text-sm text-base-content/50">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  const hasCoords =
    analysis &&
    'coords' in analysis.result &&
    (analysis.result as PcaResult | UmapResult | TsneResult).coords.length > 0;

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-4 p-6">
      <header>
        <h1 className="text-base font-semibold">Visual Analytics</h1>
        <p className="text-xs text-base-content/50">
          Embedding artefacts saved under the project's recordings tree.
        </p>
      </header>

      {error && (
        <div className="rounded-box border border-error/40 bg-error/10 px-3 py-2 text-xs text-error">
          {error}
        </div>
      )}

      <section className="rounded-box border border-base-300 bg-base-200 p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="join">
            {METHODS.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`btn btn-xs join-item ${method === m.id ? 'btn-primary' : ''}`}
                onClick={() => useVisualizationStore.setState({ method: m.id })}
                disabled={!selected}
              >
                {m.label}
              </button>
            ))}
          </div>
          {embeddings.length > 0 && (
            <select
              className="select select-bordered select-xs w-80"
              value={selected?.path ?? ''}
              onChange={(e) => {
                const f = embeddings.find((x) => x.path === e.target.value);
                if (f) useVisualizationStore.setState({ selectedEmbedding: f });
              }}
            >
              {embeddings.map((e) => (
                <option key={e.path} value={e.path}>
                  {e.name} ({e.shape.join('×')})
                </option>
              ))}
            </select>
          )}
        </div>
        {embeddings.length === 0 && !loading && (
          <p className="text-xs text-base-content/40">
            No embeddings yet — run inference in Model Laboratory first.
          </p>
        )}
      </section>

      {analysis && hasCoords && <ScatterPlot analysis={analysis} />}
      {analysis && analysis.method === 'cluster' && (
        <ClusterChart result={analysis.result as ClusterResult} />
      )}
      {loading && (
        <p className="text-xs text-base-content/40">
          Computing {method.toUpperCase()}…
        </p>
      )}
    </div>
  );
}

function ScatterPlot({
  analysis
}: {
  analysis: NonNullable<
    ReturnType<typeof useVisualizationStore.getState>['analysis']
  >;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const result = analysis.result as PcaResult | UmapResult | TsneResult;
  const isPca = analysis.method === 'pca';
  const isTsne = analysis.method === 'tsne';

  useEffect(() => {
    const el = ref.current;
    if (!el || !result.coords.length) return;

    const xs = result.coords.map((c) => c[0]);
    const ys = result.coords.map((c) => c[1]);
    const text = result.coords.map((_, i) => `window ${i}`);

    const traces: Data[] = [
      {
        type: 'scattergl',
        mode: 'markers',
        x: xs,
        y: ys,
        text,
        marker: {
          size: 8,
          color: xs.map((_, i) => i),
          colorscale: 'Viridis',
          colorbar: { title: { text: 'window' }, thickness: 8 }
        },
        hovertemplate: '%{text}<br>x %{x:.3f} · y %{y:.3f}<extra></extra>'
      }
    ];
    const layout: Partial<Layout> = {
      height: 420,
      margin: { l: 60, r: 20, t: 30, b: 50 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#9a9a9a', size: 11 },
      xaxis: {
        title: {
          text: isPca
            ? `PC1 (${(((result as PcaResult).explained_variance_ratio?.[0] ?? 0) * 100).toFixed(1)}%)`
            : isTsne
              ? 't-SNE-1'
              : 'UMAP-1'
        },
        gridcolor: '#2a2a2e'
      },
      yaxis: {
        title: {
          text: isPca
            ? `PC2 (${(((result as PcaResult).explained_variance_ratio?.[1] ?? 0) * 100).toFixed(1)}%)`
            : isTsne
              ? 't-SNE-2'
              : 'UMAP-2'
        },
        gridcolor: '#2a2a2e'
      },
      title: {
        text: `${result.source} — ${result.input_shape.join('×')} inputs`,
        font: { size: 12 }
      }
    };
    void Plotly.react(el, traces, layout, {
      displaylogo: false,
      responsive: true
    });
    return () => Plotly.purge(el);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis]);

  return <div ref={ref} className="w-full" />;
}

function ClusterChart({ result }: { result: ClusterResult }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const labels = Object.keys(result.cluster_sizes).sort(
      (a, b) => Number(a) - Number(b)
    );
    const traces: Data[] = [
      {
        type: 'bar',
        x: labels.map((l) => `cluster ${l}`),
        y: labels.map((l) => result.cluster_sizes[l]),
        marker: { color: '#7c9eff' }
      }
    ];
    const layout: Partial<Layout> = {
      height: 300,
      margin: { l: 50, r: 20, t: 30, b: 50 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#9a9a9a', size: 11 },
      xaxis: { gridcolor: '#2a2a2e' },
      yaxis: { title: { text: 'windows' }, gridcolor: '#2a2a2e' },
      title: {
        text:
          `${result.source} — ${result.n_clusters} clusters` +
          (result.silhouette != null
            ? ` · silhouette ${result.silhouette.toFixed(3)}`
            : ''),
        font: { size: 12 }
      }
    };
    void Plotly.react(el, traces, layout, {
      displaylogo: false,
      responsive: true
    });
    return () => Plotly.purge(el);
  }, [result]);

  return <div ref={ref} className="w-full" />;
}
