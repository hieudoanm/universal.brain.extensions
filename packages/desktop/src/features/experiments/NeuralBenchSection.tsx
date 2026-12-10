import { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { useBenchmarkStore } from '../../stores/benchmarkStore';
import { useProjectStore } from '../../stores/projectStore';

export function NeuralBenchSection() {
  const project = useProjectStore((s) => s.current);
  const info = useBenchmarkStore((s) => s.info);
  const runs = useBenchmarkStore((s) => s.runs);
  const running = useBenchmarkStore((s) => s.running);
  const error = useBenchmarkStore((s) => s.error);
  const refreshInfo = useBenchmarkStore((s) => s.refreshInfo);
  const refreshRuns = useBenchmarkStore((s) => s.refreshRuns);
  const run = useBenchmarkStore((s) => s.run);

  const [device, setDevice] = useState('eeg');
  const [tasks, setTasks] = useState('');
  const [models, setModels] = useState('');
  const [debug, setDebug] = useState(true);
  const [download, setDownload] = useState(false);

  useEffect(() => {
    void refreshInfo();
    void refreshRuns();
  }, [project?.id, refreshInfo, refreshRuns]);

  if (!project) return null;

  const cuda = info?.hardware.cuda_available ?? false;
  const taskList = tasks
    .split(',')
    .map((t) => t.trim())
    .filter(Boolean);
  const modelList = models
    .split(',')
    .map((m) => m.trim())
    .filter(Boolean);

  return (
    <section className="rounded-box border-base-300 bg-base-200 border p-4">
      <div className="mb-1 flex items-center justify-between">
        <h2 className="text-base-content/50 text-xs font-semibold tracking-wider uppercase">
          NeuralBench
        </h2>
        {info && (
          <span
            className={`text-[10px] ${cuda ? 'text-success' : 'text-warning'}`}
            title={info.hardware.cuda_names.join(', ') || undefined}>
            {cuda
              ? `CUDA: ${info.hardware.cuda_names[0] ?? 'available'}`
              : 'no CUDA — debug mode only'}
          </span>
        )}
      </div>
      <p className="text-base-content/45 mb-3 text-[11px]">{info?.note}</p>

      {error && (
        <div className="rounded-box border-error/40 bg-error/10 text-error mb-3 border px-3 py-2 text-xs">
          {error}
        </div>
      )}

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-base-content/50 flex flex-col gap-1 text-[11px]">
          Device
          <select
            className="select select-bordered select-xs"
            value={device}
            onChange={(e) => setDevice(e.target.value)}>
            {(info?.devices ?? ['eeg', 'meg', 'ieeg', 'fmri', 'fnirs']).map(
              (d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              )
            )}
          </select>
        </label>
        <label className="text-base-content/50 flex flex-col gap-1 text-[11px]">
          Tasks (comma-separated, e.g.{' '}
          {info?.tasks.slice(0, 3).join(', ') || '…'})
          <input
            className="input input-bordered input-xs font-mono"
            placeholder="age, memory"
            value={tasks}
            onChange={(e) => setTasks(e.target.value)}
          />
        </label>
        <label className="text-base-content/50 flex flex-col gap-1 text-[11px]">
          Models (empty = all registered)
          <input
            className="input input-bordered input-xs font-mono"
            placeholder="universal-brain, atcnet"
            value={models}
            onChange={(e) => setModels(e.target.value)}
          />
        </label>
        <div className="text-base-content/60 flex items-end gap-4 pb-1 text-[11px]">
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              className="checkbox checkbox-xs"
              checked={debug}
              onChange={(e) => setDebug(e.target.checked)}
            />
            debug (CPU)
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              className="checkbox checkbox-xs"
              checked={download}
              onChange={(e) => setDownload(e.target.checked)}
            />
            download datasets
          </label>
        </div>
      </div>

      <button
        className="btn btn-primary btn-xs mt-3"
        disabled={running || !taskList.length || (!debug && !cuda)}
        title={!debug && !cuda ? 'Non-debug runs require CUDA' : undefined}
        onClick={() =>
          void run({
            device,
            tasks: taskList,
            models: modelList,
            debug,
            download,
          })
        }>
        <Play size={11} /> {running ? 'Benchmark running…' : 'Run benchmark'}
      </button>
      {!debug && !cuda && (
        <p className="text-warning mt-1 text-[11px]">
          Full benchmarks need CUDA; enable debug mode or use a GPU machine.
        </p>
      )}

      {runs.length > 0 && (
        <div className="mt-4 space-y-1.5">
          <div className="text-base-content/40 text-[10px] tracking-wider uppercase">
            Past runs
          </div>
          {runs.map((r) => (
            <div
              key={r.id}
              className="rounded-box border-base-300 bg-base-100 flex items-center justify-between border px-3 py-1.5 text-xs">
              <span className="text-base-content/70 font-mono">{r.id}</span>
              <span className="text-base-content/50 truncate">
                {r.device} · {r.tasks.join(', ')} · {r.debug ? 'debug' : 'full'}{' '}
                · {new Date(r.created_at).toLocaleString()}
              </span>
              <span className="text-base-content/60">
                {r.n_results} results
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
