import { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { engineCall } from '../../services/backend';
import { useExperimentStore } from '../../stores/experimentStore';
import { useProjectStore } from '../../stores/projectStore';
import type { ReportFile } from '../../types';

const FORMATS = ['markdown', 'html', 'pdf', 'csv', 'json'] as const;

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB'];
  const i = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

export function ReportsPage() {
  const project = useProjectStore((s) => s.current);
  const experiments = useExperimentStore((s) => s.experiments);
  const refreshExperiments = useExperimentStore((s) => s.refresh);
  const [reports, setReports] = useState<ReportFile[]>([]);
  const [fmt, setFmt] = useState<(typeof FORMATS)[number]>('markdown');
  const [exporting, setExporting] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const refreshReports = async () => {
    if (!project) return;
    setReports(
      await engineCall<ReportFile[]>('reports.list', {
        project_root: project.root_path
      })
    );
  };

  useEffect(() => {
    void refreshExperiments();
    void refreshReports();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project?.id]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Research Reports</h1>
          <p className="mt-1 text-sm text-base-content/50">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  const exportOne = async (recordPath: string, id: string) => {
    setExporting(id);
    setNotice(null);
    try {
      const res = await engineCall<{ path: string }>('reports.export', {
        project_root: project.root_path,
        record_path: recordPath,
        format: fmt
      });
      setNotice(`Exported → ${res.path}`);
      await refreshReports();
    } catch (e) {
      setNotice(`Export failed: ${String(e)}`);
    } finally {
      setExporting(null);
    }
  };

  return (
    <div className="mx-auto flex max-w-4xl flex-col gap-5 p-6">
      <header className="flex items-start justify-between">
        <div>
          <h1 className="text-base font-semibold">Research Reports</h1>
          <p className="text-xs text-base-content/50">
            Export experiment and benchmark records with full provenance.
          </p>
        </div>
        <label className="flex items-center gap-2 text-[11px] text-base-content/50">
          Format
          <select
            className="select select-bordered select-xs"
            value={fmt}
            onChange={(e) => setFmt(e.target.value as (typeof FORMATS)[number])}
          >
            {FORMATS.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </label>
      </header>

      {notice && (
        <div className="rounded-box border border-base-300 bg-base-200 px-3 py-2 text-xs text-base-content/70">
          {notice}
        </div>
      )}

      <section>
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-base-content/50">
          Experiment records ({experiments.length})
        </h2>
        <div className="space-y-2">
          {experiments.map((e) => (
            <div
              key={e.id}
              className="flex items-center justify-between rounded-box border border-base-300 bg-base-200 px-3 py-2 text-xs"
            >
              <div className="min-w-0">
                <div className="font-mono text-base-content/80">{e.id}</div>
                <div className="truncate text-base-content/45">
                  {e.model} · {e.split} ·{' '}
                  {new Date(e.created_at).toLocaleString()}
                </div>
              </div>
              <button
                className="btn btn-ghost btn-xs"
                disabled={exporting === e.id || !e.record_path}
                onClick={() =>
                  e.record_path && void exportOne(e.record_path, e.id)
                }
              >
                <Download size={11} />{' '}
                {exporting === e.id ? '…' : `Export ${fmt}`}
              </button>
            </div>
          ))}
          {experiments.length === 0 && (
            <p className="text-xs text-base-content/40">
              No experiments yet — run one in Experiment Studio.
            </p>
          )}
        </div>
      </section>

      <section>
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-base-content/50">
          Generated reports ({reports.length})
        </h2>
        <div className="space-y-1">
          {reports.map((r) => (
            <div
              key={r.path}
              className="flex items-center justify-between rounded-box border border-base-300 bg-base-200 px-3 py-1.5 text-xs"
            >
              <span className="truncate font-mono text-base-content/70">
                {r.name}
              </span>
              <span className="text-base-content/40">
                {formatBytes(r.size_bytes)}
              </span>
            </div>
          ))}
          {reports.length === 0 && (
            <p className="text-xs text-base-content/40">
              Nothing exported yet.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
