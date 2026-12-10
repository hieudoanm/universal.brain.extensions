import { useEffect, useState } from 'react';
import { Download, Play } from 'lucide-react';
import { useDatasetStore } from '../../stores/datasetStore';
import { initModelEvents, useModelStore } from '../../stores/modelStore';
import { useProjectStore } from '../../stores/projectStore';
import type { ModelDevice } from '../../types';

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

const DEVICES: { id: ModelDevice; label: string }[] = [
  { id: 'eeg', label: 'EEG' },
  { id: 'meg', label: 'MEG' },
  { id: 'ieeg', label: 'iEEG' },
  { id: 'fnirs', label: 'fNIRS' },
  { id: 'fmri', label: 'fMRI' }
];

export function ModelLaboratoryPage() {
  const project = useProjectStore((s) => s.current);
  const catalogue = useModelStore((s) => s.catalogue);
  const status = useModelStore((s) => s.status);
  const downloads = useModelStore((s) => s.downloads);
  const inference = useModelStore((s) => s.inference);
  const refresh = useModelStore((s) => s.refresh);
  const download = useModelStore((s) => s.download);
  const runInference = useModelStore((s) => s.runInference);
  const cancel = useModelStore((s) => s.cancel);

  const recordings = useDatasetStore((s) => s.recordings);
  const refreshRecordings = useDatasetStore((s) => s.refresh);

  const [size, setSize] = useState('tiny');
  const [device, setDevice] = useState<ModelDevice>('meg');
  const [recordingPath, setRecordingPath] = useState('');
  const [duration, setDuration] = useState(8);
  const [maxWindows, setMaxWindows] = useState(16);

  useEffect(() => {
    initModelEvents();
    void refresh();
    void refreshRecordings();
  }, [refresh, refreshRecordings]);

  useEffect(() => {
    if (recordings.length && !recordingPath) {
      setRecordingPath(recordings[0].path);
    }
  }, [recordings, recordingPath]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Model Laboratory</h1>
          <p className="mt-1 text-sm text-base-content/50">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto flex max-w-6xl flex-col gap-5 p-6">
      <header>
        <h1 className="text-base font-semibold">Model Laboratory</h1>
        <p className="text-xs text-base-content/50">
          {catalogue?.license_note ?? 'Universal Brain checkpoints'} · weights
          download from Hugging Face on first use
        </p>
      </header>

      {/* Model catalogue */}
      <section>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {catalogue?.models.map((m) => {
            const st = status[m.id];
            const dl = downloads[m.id];
            return (
              <div
                key={m.id}
                className={`rounded-box border p-3 ${
                  size === m.id
                    ? 'border-primary/60 bg-primary/5'
                    : 'border-base-300 bg-base-200'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-medium">{m.name}</div>
                    <div className="text-[11px] text-base-content/45">
                      {m.architecture} · {m.parameters_m}M params ·{' '}
                      {m.token_dim}d tokens
                    </div>
                  </div>
                  <button
                    className={`btn btn-xs ${size === m.id ? 'btn-primary' : 'btn-ghost'}`}
                    disabled={!m.available}
                    onClick={() => setSize(m.id)}
                  >
                    {size === m.id ? 'Selected' : 'Select'}
                  </button>
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px] text-base-content/50">
                  <span>{m.license}</span>
                  {m.available ? (
                    st?.downloaded ? (
                      <span className="text-success">
                        downloaded · {formatBytes(st.size_bytes)}
                      </span>
                    ) : dl ? (
                      <span className="text-warning">
                        downloading {formatBytes(dl.done)}
                      </span>
                    ) : (
                      <button
                        className="btn btn-ghost btn-xs"
                        onClick={() => void download(m.id)}
                      >
                        <Download size={11} /> Download
                      </button>
                    )
                  ) : (
                    <span className="text-base-content/35">
                      {m.unavailable_reason}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Inference panel */}
      <section className="rounded-box border border-base-300 bg-base-200 p-4">
        <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-base-content/50">
          Run inference — {size} / {device}
        </h2>
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1 text-[11px] text-base-content/50">
            Recording
            <select
              className="select select-bordered select-xs w-64"
              value={recordingPath}
              onChange={(e) => setRecordingPath(e.target.value)}
            >
              {recordings.map((r) => (
                <option key={r.path} value={r.path}>
                  {r.name}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-base-content/50">
            Device
            <select
              className="select select-bordered select-xs"
              value={device}
              onChange={(e) => setDevice(e.target.value as ModelDevice)}
            >
              {DEVICES.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.label}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-base-content/50">
            Window (s)
            <input
              type="number"
              className="input input-bordered input-xs w-20"
              value={duration}
              min={1}
              onChange={(e) => setDuration(Number(e.target.value))}
            />
          </label>
          <label className="flex flex-col gap-1 text-[11px] text-base-content/50">
            Max windows
            <input
              type="number"
              className="input input-bordered input-xs w-20"
              value={maxWindows}
              min={1}
              max={64}
              onChange={(e) => setMaxWindows(Number(e.target.value))}
            />
          </label>
          <button
            className="btn btn-primary btn-xs"
            disabled={
              inference.running || !recordingPath || !status[size]?.downloaded
            }
            onClick={() =>
              void runInference({
                recording_path: recordingPath,
                size,
                device,
                duration,
                max_windows: maxWindows
              })
            }
          >
            <Play size={11} />{' '}
            {inference.running ? 'Running…' : 'Extract embeddings'}
          </button>
        </div>
        {!status[size]?.downloaded && (
          <p className="mt-2 text-[11px] text-base-content/45">
            Download the {size} checkpoint above first.
          </p>
        )}

        {inference.running && (
          <div className="mt-3">
            <div className="flex items-center gap-2">
              <progress
                className="progress progress-primary min-w-0 flex-1"
                value={inference.fraction * 100}
                max={100}
              />
              {inference.jobId && (
                <button
                  type="button"
                  className="btn btn-xs btn-ghost text-error"
                  onClick={() => void cancel(inference.jobId!)}
                >
                  Cancel
                </button>
              )}
            </div>
            <p className="mt-1 text-[11px] text-base-content/50">
              {inference.stage} — {inference.detail ?? ''}
            </p>
          </div>
        )}
        {inference.error && (
          <p className="mt-3 text-xs text-error">{inference.error}</p>
        )}

        {inference.result && (
          <div className="mt-3 grid grid-cols-2 gap-x-6 gap-y-1 rounded-box border border-base-300 bg-base-100 p-3 text-xs sm:grid-cols-3">
            <KV
              label="Tokens shape"
              value={`(${inference.result.tokens_shape.join(', ')})`}
            />
            <KV
              label="Pooled shape"
              value={`(${inference.result.pooled_shape.join(', ')})`}
            />
            <KV label="Windows" value={String(inference.result.windows)} />
            <KV label="Token dim" value={String(inference.result.token_dim)} />
            <KV label="Dtype" value={inference.result.dtype} />
            <KV label="Compute" value={inference.result.compute_device} />
            <KV label="Torch" value={inference.result.torch_version} />
            <KV
              label="Window"
              value={`${inference.result.window_duration_s}s @ ${inference.result.starts_s.length} starts`}
            />
            <KV label="Saved" value={inference.result.pooled_path} />
          </div>
        )}
      </section>
    </div>
  );
}

function KV({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <div className="text-[10px] uppercase tracking-wider text-base-content/40">
        {label}
      </div>
      <div
        className="truncate font-mono text-[11px] text-base-content/80"
        title={value}
      >
        {value}
      </div>
    </div>
  );
}
