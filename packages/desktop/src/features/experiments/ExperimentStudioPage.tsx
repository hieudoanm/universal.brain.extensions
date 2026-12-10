import { useEffect, useState, type ReactNode } from 'react';
import { Play } from 'lucide-react';
import { useExperimentStore } from '../../stores/experimentStore';
import { useProjectStore } from '../../stores/projectStore';
import { useVisualizationStore } from '../../stores/visualizationStore';
import { NeuralBenchSection } from './NeuralBenchSection';

const MODELS = [
  { id: 'logistic_regression', label: 'Logistic regression' },
  { id: 'linear_regression', label: 'Linear regression' },
  { id: 'svc', label: 'SVM (RBF)' },
  { id: 'random_forest', label: 'Random forest' },
];

const SPLITS = [
  {
    id: 'block',
    label: 'Temporal block (leakage-safe)',
    hint: 'train = early windows, test = late windows',
  },
  {
    id: 'group',
    label: 'Group-held-out',
    hint: 'windows sharing a group id stay together',
  },
  { id: 'random', label: 'Random', hint: 'may leak if windows are correlated' },
];

const LABEL_SOURCES = [
  {
    id: 'events',
    label: 'Stimulus events in recording',
    hint: 'needs inference metadata sidecar',
  },
  {
    id: 'synthetic',
    label: 'Synthetic per-window labels',
    hint: 'smoke test only — not a scientific evaluation',
  },
];

const EVENT_POLICIES = [
  { id: 'majority_overlap', label: 'Majority overlap (default)' },
  { id: 'onset', label: 'Window onset in event' },
  { id: 'overlap', label: 'Any overlap' },
  { id: 'nearest', label: 'Nearest event' },
];

export function ExperimentStudioPage() {
  const project = useProjectStore((s) => s.current);
  const embeddings = useVisualizationStore((s) => s.embeddings);
  const refreshEmbeddings = useVisualizationStore((s) => s.refreshEmbeddings);

  const experiments = useExperimentStore((s) => s.experiments);
  const running = useExperimentStore((s) => s.running);
  const error = useExperimentStore((s) => s.error);
  const lastResult = useExperimentStore((s) => s.lastResult);
  const compareResult = useExperimentStore((s) => s.compareResult);
  const comparing = useExperimentStore((s) => s.comparing);
  const compare = useExperimentStore((s) => s.compare);
  const refreshExperiments = useExperimentStore((s) => s.refresh);
  const run = useExperimentStore((s) => s.run);

  const [embeddingPath, setEmbeddingPath] = useState('');
  const [model, setModel] = useState('logistic_regression');
  const [split, setSplit] = useState('block');
  const [testSize, setTestSize] = useState(0.25);
  const [seed, setSeed] = useState(0);
  const [labelSource, setLabelSource] = useState('events');
  const [eventPolicy, setEventPolicy] = useState('majority_overlap');
  const [includeCodes, setIncludeCodes] = useState('');
  const [groupsInput, setGroupsInput] = useState('');
  const [cvFolds, setCvFolds] = useState(0);

  useEffect(() => {
    void refreshEmbeddings();
    void refreshExperiments();
  }, [project?.id, refreshEmbeddings, refreshExperiments]);

  useEffect(() => {
    if (embeddings.length && !embeddingPath)
      setEmbeddingPath(embeddings[0].path);
  }, [embeddings, embeddingPath]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Experiment Studio</h1>
          <p className="text-base-content/50 mt-1 text-sm">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-5 p-6">
      <header>
        <h1 className="text-base font-semibold">Experiment Studio</h1>
        <p className="text-base-content/50 text-xs">
          Downstream decoding on saved embeddings. Splits are designed to
          prevent data leakage.
        </p>
      </header>

      {error && (
        <div className="rounded-box border-error/40 bg-error/10 text-error border px-3 py-2 text-xs">
          {error}
        </div>
      )}

      <section className="rounded-box border-base-300 bg-base-200 border p-4">
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Embedding source">
            <select
              className="select select-bordered select-xs w-full"
              value={embeddingPath}
              onChange={(e) => setEmbeddingPath(e.target.value)}>
              {embeddings.map((e) => (
                <option key={e.path} value={e.path}>
                  {e.name} ({e.shape.join('×')})
                </option>
              ))}
            </select>
            {embeddings.length === 0 && (
              <p className="text-base-content/40 mt-1 text-[11px]">
                No embeddings — run inference in Model Laboratory first.
              </p>
            )}
          </Field>

          <Field label="Labels">
            <select
              className="select select-bordered select-xs w-full"
              value={labelSource}
              onChange={(e) => setLabelSource(e.target.value)}>
              {LABEL_SOURCES.map((l) => (
                <option key={l.id} value={l.id} title={l.hint}>
                  {l.label}
                </option>
              ))}
            </select>
          </Field>

          <Field label="Decoder">
            <select
              className="select select-bordered select-xs w-full"
              value={model}
              onChange={(e) => setModel(e.target.value)}>
              {MODELS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </Field>

          <Field label="Split strategy">
            <select
              className="select select-bordered select-xs w-full"
              value={split}
              onChange={(e) => setSplit(e.target.value)}>
              {SPLITS.map((s) => (
                <option key={s.id} value={s.id} title={s.hint}>
                  {s.label}
                </option>
              ))}
            </select>
          </Field>

          <Field label={`Test fraction (${Math.round(testSize * 100)}%)`}>
            <input
              type="range"
              min={0.1}
              max={0.5}
              step={0.05}
              value={testSize}
              onChange={(e) => setTestSize(Number(e.target.value))}
              className="w-full"
            />
          </Field>

          <Field label={`Seed (${seed})`}>
            <input
              type="number"
              className="input input-bordered input-xs w-full"
              value={seed}
              onChange={(e) => setSeed(Number(e.target.value))}
            />
          </Field>

          {labelSource === 'events' && (
            <Field label="Event alignment policy">
              <select
                className="select select-bordered select-xs w-full"
                value={eventPolicy}
                onChange={(e) => setEventPolicy(e.target.value)}>
                {EVENT_POLICIES.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </Field>
          )}

          {labelSource === 'events' && (
            <Field label="Event codes to count (comma-separated; empty = all)">
              <input
                className="input input-bordered input-xs w-full font-mono"
                placeholder="1, 2"
                value={includeCodes}
                onChange={(e) => setIncludeCodes(e.target.value)}
              />
            </Field>
          )}

          {split === 'group' && (
            <Field label="Group ids — one per window, comma-separated">
              <input
                className="input input-bordered input-xs w-full font-mono"
                placeholder="sub-01, sub-01, sub-02, …"
                value={groupsInput}
                onChange={(e) => setGroupsInput(e.target.value)}
              />
            </Field>
          )}

          <Field label="CV folds (0 = off)">
            <input
              type="number"
              min={0}
              max={10}
              className="input input-bordered input-xs w-full"
              value={cvFolds}
              onChange={(e) => setCvFolds(Number(e.target.value))}
            />
          </Field>
        </div>

        <button
          className="btn btn-primary btn-xs mt-4"
          disabled={running || !embeddingPath}
          onClick={() =>
            void run({
              embedding_path: embeddingPath,
              model,
              split,
              test_size: testSize,
              seed,
              label_source: labelSource,
              event_policy: labelSource === 'events' ? eventPolicy : undefined,
              include_codes:
                labelSource === 'events'
                  ? includeCodes
                      .split(',')
                      .map((c) => c.trim())
                      .filter(Boolean)
                  : undefined,
              groups:
                split === 'group'
                  ? groupsInput
                      .split(',')
                      .map((g) => g.trim())
                      .filter(Boolean)
                  : undefined,
              cv_folds: cvFolds,
            })
          }>
          <Play size={11} /> {running ? 'Running…' : 'Run experiment'}
        </button>
      </section>

      {lastResult && <ResultCard rec={lastResult} />}

      <NeuralBenchSection />

      {/* History */}
      <section>
        <h2 className="text-base-content/50 mb-2 text-xs font-semibold tracking-wider uppercase">
          Saved experiments ({experiments.length})
        </h2>
        <div className="space-y-2">
          {experiments.map((e) => (
            <button
              key={e.id}
              onClick={() => useExperimentStore.setState({ lastResult: e })}
              className="rounded-box border-base-300 bg-base-200 hover:bg-base-300/40 flex w-full items-center justify-between border px-3 py-2 text-left text-xs">
              <span className="text-base-content/70 font-mono">{e.id}</span>
              <span className="text-base-content/50">
                {e.model} · {e.split} · {e.is_classification ? 'clf' : 'reg'} ·{' '}
                {new Date(e.created_at).toLocaleString()}
              </span>
              <span className="text-base-content/80 font-mono">
                {Object.entries(e.metrics)
                  .map(([k, v]) => `${k}=${v.toFixed(3)}`)
                  .join(' ')}
              </span>
            </button>
          ))}
          {experiments.length === 0 && (
            <p className="text-base-content/40 text-xs">No experiments yet.</p>
          )}
        </div>
      </section>

      {experiments.length >= 2 && (
        <CompareSection
          experiments={experiments}
          result={compareResult}
          comparing={comparing}
          onCompare={(a, b) => void compare(a, b)}
        />
      )}
    </div>
  );
}

function CompareSection({
  experiments,
  result,
  comparing,
  onCompare,
}: {
  experiments: { id: string; model: string; split: string }[];
  result: ReturnType<typeof useExperimentStore.getState>['compareResult'];
  comparing: boolean;
  onCompare: (a: string, b: string) => void;
}) {
  const [a, setA] = useState('');
  const [b, setB] = useState('');
  const opts = experiments.map((e) => (
    <option key={e.id} value={e.id}>
      {e.id} · {e.model} · {e.split}
    </option>
  ));
  return (
    <section>
      <h2 className="text-base-content/50 mb-2 text-xs font-semibold tracking-wider uppercase">
        Compare experiments
      </h2>
      <div className="flex items-center gap-2">
        <select
          className="select select-bordered select-xs flex-1"
          value={a}
          onChange={(e) => setA(e.target.value)}>
          <option value="">baseline…</option>
          {opts}
        </select>
        <span className="text-base-content/40 text-xs">vs</span>
        <select
          className="select select-bordered select-xs flex-1"
          value={b}
          onChange={(e) => setB(e.target.value)}>
          <option value="">candidate…</option>
          {opts}
        </select>
        <button
          type="button"
          className="btn btn-xs btn-primary"
          disabled={!a || !b || a === b || comparing}
          onClick={() => onCompare(a, b)}>
          {comparing ? 'Comparing…' : 'Compare'}
        </button>
      </div>
      {result && (
        <table className="mt-2 w-full text-xs">
          <thead>
            <tr className="text-base-content/50 text-left">
              <th className="py-1">metric</th>
              <th>{result.a.id}</th>
              <th>{result.b.id}</th>
              <th>Δ</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(result.metrics).map(([k, v]) => (
              <tr key={k} className="border-base-300 border-t">
                <td className="py-1 font-mono">{k}</td>
                <td className="font-mono">
                  {v.a == null ? '—' : v.a.toFixed(4)}
                </td>
                <td className="font-mono">
                  {v.b == null ? '—' : v.b.toFixed(4)}
                </td>
                <td className="font-mono">
                  {v.delta == null
                    ? '—'
                    : `${v.delta >= 0 ? '+' : ''}${v.delta.toFixed(4)}`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="text-base-content/50 flex flex-col gap-1 text-[11px]">
      {label}
      {children}
    </label>
  );
}

function ResultCard({
  rec,
}: {
  rec: NonNullable<
    ReturnType<typeof useExperimentStore.getState>['lastResult']
  >;
}) {
  return (
    <section className="rounded-box border-primary/30 bg-primary/5 border p-4">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-primary text-xs font-semibold tracking-wider uppercase">
          Result · {rec.id}
        </h2>
        <span className="text-base-content/40 font-mono text-[10px]">
          {rec.record_path}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-4">
        <KV
          label="Windows"
          value={`${rec.train_size} train / ${rec.test_size_actual} test`}
        />
        <KV
          label="Labels"
          value={`${rec.n_labels} classes, ${rec.n_dropped} dropped`}
        />
        {Object.entries(rec.metrics).map(([k, v]) => (
          <KV key={k} label={k} value={v.toFixed(4)} />
        ))}
        {rec.cv && (
          <KV
            label="CV mean"
            value={`${rec.cv.mean.toFixed(4)} (${rec.cv.folds} folds)`}
          />
        )}
      </div>
      {rec.warnings.length > 0 && (
        <ul className="mt-3 space-y-1">
          {rec.warnings.map((w, i) => (
            <li key={i} className="text-warning text-[11px]">
              ! {w}
            </li>
          ))}
        </ul>
      )}
      <p className="text-base-content/35 mt-2 text-[10px]">
        sklearn {rec.versions.sklearn} · numpy {rec.versions.numpy} · seed{' '}
        {rec.seed}
      </p>
    </section>
  );
}

function KV({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-base-content/40 text-[10px] tracking-wider uppercase">
        {label}
      </div>
      <div className="text-base-content/80 font-mono text-[11px]">{value}</div>
    </div>
  );
}
