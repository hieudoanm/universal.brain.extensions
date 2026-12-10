import { useEffect } from 'react';
import { FilePlus2, Play, RefreshCw } from 'lucide-react';
import { useDatasetStore } from '../../stores/datasetStore';
import { useProjectStore } from '../../stores/projectStore';
import { EegTrace } from '../../components/charts/EegTrace';

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB'];
  const i = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

export function DataExplorerPage() {
  const project = useProjectStore((s) => s.current);
  const recordings = useDatasetStore((s) => s.recordings);
  const selected = useDatasetStore((s) => s.selected);
  const info = useDatasetStore((s) => s.info);
  const previewChannels = useDatasetStore((s) => s.previewChannels);
  const preview = useDatasetStore((s) => s.preview);
  const loading = useDatasetStore((s) => s.loading);
  const error = useDatasetStore((s) => s.error);
  const validation = useDatasetStore((s) => s.validation);
  const refresh = useDatasetStore((s) => s.refresh);
  const importRecording = useDatasetStore((s) => s.importRecording);
  const select = useDatasetStore((s) => s.select);
  const togglePreviewChannel = useDatasetStore((s) => s.togglePreviewChannel);
  const runPreview = useDatasetStore((s) => s.runPreview);

  useEffect(() => {
    void refresh();
  }, [project?.id, refresh]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Data Explorer</h1>
          <p className="mt-1 text-sm text-base-content/50">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0">
      {/* Recordings list */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-base-300 bg-base-200">
        <div className="flex items-center justify-between border-b border-base-300 px-3 py-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-base-content/50">
            Recordings
          </span>
          <div className="flex gap-1">
            <button
              className="btn btn-ghost btn-xs btn-square"
              title="Refresh"
              onClick={() => void refresh()}
            >
              <RefreshCw size={12} />
            </button>
            <button
              className="btn btn-ghost btn-xs btn-square"
              title="Import recording"
              onClick={() => void importRecording()}
            >
              <FilePlus2 size={12} />
            </button>
          </div>
        </div>
        <ul className="flex-1 overflow-y-auto">
          {recordings.map((r) => (
            <li key={r.path}>
              <button
                onClick={() => void select(r)}
                className={`flex w-full flex-col px-3 py-2 text-left text-[13px] hover:bg-base-300/50 ${
                  selected?.path === r.path ? 'bg-primary/10 text-primary' : ''
                }`}
              >
                <span className="truncate font-medium">{r.name}</span>
                <span className="text-[11px] text-base-content/40">
                  {r.format.toUpperCase()} · {formatBytes(r.size_bytes)}
                </span>
              </button>
            </li>
          ))}
          {recordings.length === 0 && !loading && (
            <li className="px-3 py-4 text-xs text-base-content/40">
              No recordings yet. Import a FIF, EDF, BrainVision, EEGLAB or SNIRF
              file.
            </li>
          )}
        </ul>
      </aside>

      {/* Detail pane */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-4">
        {error && (
          <div className="mb-3 rounded-box border border-error/40 bg-error/10 px-3 py-2 text-xs text-error">
            {error}
          </div>
        )}

        {validation && !validation.valid && (
          <div className="mb-3 rounded-box border border-error/40 bg-error/10 px-3 py-2 text-xs text-error">
            {validation.errors.join('; ')}
          </div>
        )}
        {validation?.valid && validation.warnings.length > 0 && (
          <div className="mb-3 rounded-box border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
            {validation.warnings.join('; ')}
          </div>
        )}

        {!selected && (
          <div className="flex flex-1 items-center justify-center text-sm text-base-content/40">
            Select a recording to inspect it.
          </div>
        )}

        {selected && info && (
          <>
            <header className="mb-3">
              <h1 className="text-sm font-semibold">{info.name}</h1>
              <p className="text-xs text-base-content/50">
                {info.format.toUpperCase()}
                {info.kind && info.kind !== 'timeseries'
                  ? ` · ${info.kind}`
                  : ''}
                {info.sfreq != null && ` · ${info.sfreq} Hz`}
                {info.n_channels > 0 && ` · ${info.n_channels} channels`}
                {info.duration_s > 0 && ` · ${info.duration_s.toFixed(1)} s`}
                {info.shape && ` · shape ${info.shape.join('×')}`}
                {` · ${formatBytes(info.size_bytes)}`}
              </p>
            </header>

            <div className="mb-3 grid grid-cols-2 gap-x-6 gap-y-1 rounded-box border border-base-300 bg-base-200 p-3 text-xs sm:grid-cols-4">
              <Meta label="Channels" value={String(info.n_channels)} />
              <Meta
                label="Types"
                value={Object.entries(info.channel_types)
                  .map(([t, n]) => `${t}:${n}`)
                  .join(' ')}
              />
              <Meta
                label="Bad channels"
                value={info.bads.join(', ') || 'none'}
              />
              <Meta
                label="Filters"
                value={
                  info.highpass || info.lowpass
                    ? `${info.highpass}–${info.lowpass} Hz`
                    : 'none'
                }
              />
            </div>

            {/* Channel picker — only for channelized timeseries */}
            {info.kind === 'cifti-scalar' ? (
              <p className="mb-3 text-xs text-base-content/40">
                Scalar CIFTI map — no timeseries to preview.
              </p>
            ) : (
              <div className="mb-3">
                <div className="mb-1 flex items-center justify-between">
                  <span className="text-[11px] font-semibold uppercase tracking-wider text-base-content/50">
                    {info.channel_names.length > 0
                      ? `Preview channels (${previewChannels.length}/${info.channel_names.length})`
                      : 'Preview'}
                  </span>
                  <button
                    className="btn btn-primary btn-xs"
                    disabled={loading}
                    onClick={() => void runPreview()}
                  >
                    <Play size={11} /> {preview ? 'Refresh preview' : 'Preview'}
                  </button>
                </div>
                {info.channel_names.length === 0 && info.n_channels > 1 && (
                  <p className="mb-1 text-[11px] text-base-content/40">
                    {info.n_channels} nodes — preview shows up to 512 evenly
                    spaced.
                  </p>
                )}
                {info.channel_names.length > 0 && (
                  <div className="flex max-h-24 flex-wrap gap-x-3 gap-y-0.5 overflow-y-auto rounded-box border border-base-300 bg-base-200 p-2">
                    {info.channel_names.map((name) => {
                      const checked = previewChannels.includes(name);
                      const isBad = info.bads.includes(name);
                      return (
                        <label
                          key={name}
                          className={`flex cursor-pointer items-center gap-1 text-[11px] ${
                            isBad ? 'text-error' : 'text-base-content/70'
                          }`}
                        >
                          <input
                            type="checkbox"
                            className="checkbox checkbox-xs"
                            checked={checked}
                            onChange={() => togglePreviewChannel(name)}
                          />
                          {name}
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {preview && (
              <EegTrace
                data={preview.data}
                nChannels={preview.meta.shape[0]}
                nTimes={preview.meta.shape[1]}
                channelNames={preview.meta.channel_names}
                bads={preview.meta.bads}
                sfreq={preview.meta.sfreq}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}

function Meta({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <div className="text-[10px] uppercase tracking-wider text-base-content/40">
        {label}
      </div>
      <div className="truncate text-base-content/80" title={value}>
        {value}
      </div>
    </div>
  );
}
