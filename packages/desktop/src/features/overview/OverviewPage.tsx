import { useEffect, useState } from 'react';
import { FolderOpen, FolderPlus, RefreshCw } from 'lucide-react';
import { openProjectDialog } from '../../services/backend';
import { useApplicationStore } from '../../stores/applicationStore';
import { useProjectStore } from '../../stores/projectStore';

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function formatUptime(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function OverviewPage() {
  const projects = useProjectStore((s) => s.projects);
  const current = useProjectStore((s) => s.current);
  const create = useProjectStore((s) => s.create);
  const open = useProjectStore((s) => s.open);
  const health = useApplicationStore((s) => s.health);
  const stats = useApplicationStore((s) => s.stats);
  const restartWorker = useApplicationStore((s) => s.restartWorker);
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState('');

  useEffect(() => {
    void useProjectStore.getState().refresh();
  }, []);

  const handleCreate = async () => {
    if (!newName.trim()) return;
    const root = await openProjectDialog();
    if (!root) return;
    await create(newName.trim(), root);
    setCreating(false);
    setNewName('');
  };

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-6 p-6">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-base font-semibold">Overview</h1>
          <p className="text-xs text-base-content/50">
            {current ? `Project: ${current.name}` : 'No project open'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            className="btn btn-ghost btn-xs"
            onClick={() => void restartWorker()}
          >
            <RefreshCw size={12} /> Restart engine
          </button>
          <button
            className="btn btn-primary btn-xs"
            onClick={() => setCreating((v) => !v)}
          >
            <FolderPlus size={12} /> New project
          </button>
        </div>
      </header>

      {creating && (
        <div className="flex items-center gap-2 rounded-box border border-base-300 bg-base-200 p-3">
          <input
            autoFocus
            className="input input-bordered input-xs w-56"
            placeholder="Project name"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && void handleCreate()}
          />
          <button
            className="btn btn-primary btn-xs"
            onClick={() => void handleCreate()}
          >
            Choose folder & create
          </button>
        </div>
      )}

      <section>
        <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-base-content/50">
          Projects
        </h2>
        <div className="grid gap-2 sm:grid-cols-2">
          {projects.map((p) => (
            <button
              key={p.id}
              onClick={() => open(p)}
              className={`flex items-start gap-3 rounded-box border p-3 text-left transition-colors ${
                current?.id === p.id
                  ? 'border-primary/50 bg-primary/10'
                  : 'border-base-300 bg-base-200 hover:border-base-300/80 hover:bg-base-300/40'
              }`}
            >
              <FolderOpen
                size={16}
                className="mt-0.5 shrink-0 text-base-content/50"
              />
              <span className="min-w-0">
                <span className="block truncate text-sm font-medium">
                  {p.name}
                </span>
                <span className="block truncate text-[11px] text-base-content/45">
                  {p.root_path}
                </span>
                <span className="block text-[11px] text-base-content/35">
                  Modified {new Date(p.modified_at).toLocaleString()}
                </span>
              </span>
            </button>
          ))}
          {projects.length === 0 && (
            <p className="text-sm text-base-content/40">
              No projects yet. Create one to get started.
            </p>
          )}
        </div>
      </section>

      <div className="grid gap-4 sm:grid-cols-2">
        <section className="rounded-box border border-base-300 bg-base-200 p-4">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-base-content/50">
            Engine
          </h2>
          <dl className="space-y-1 text-xs">
            <div className="flex justify-between">
              <dt className="text-base-content/50">Status</dt>
              <dd>{health?.status ?? '…'}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-base-content/50">Python</dt>
              <dd>{health?.python_version ?? '—'}</dd>
            </div>
            {health?.detail && (
              <div className="pt-1 text-[11px] text-error/80">
                {health.detail}
              </div>
            )}
            {health && Object.keys(health.packages).length > 0 && (
              <div className="pt-2">
                <dt className="mb-1 text-base-content/50">Packages</dt>
                {Object.entries(health.packages).map(([name, version]) => (
                  <div
                    key={name}
                    className="flex justify-between font-mono text-[11px]"
                  >
                    <span className="text-base-content/60">{name}</span>
                    <span className="text-base-content/40">
                      {version ?? 'missing'}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </dl>
        </section>

        <section className="rounded-box border border-base-300 bg-base-200 p-4">
          <h2 className="mb-2 text-xs font-semibold uppercase tracking-wider text-base-content/50">
            System
          </h2>
          {stats ? (
            <dl className="space-y-1 text-xs">
              <div className="flex justify-between">
                <dt className="text-base-content/50">CPU</dt>
                <dd>{stats.cpu_percent.toFixed(1)}%</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-base-content/50">Memory</dt>
                <dd>
                  {formatBytes(stats.memory_used_bytes)} /{' '}
                  {formatBytes(stats.memory_total_bytes)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-base-content/50">Disk</dt>
                <dd>
                  {formatBytes(stats.disk_used_bytes)} /{' '}
                  {formatBytes(stats.disk_total_bytes)}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-base-content/50">Uptime</dt>
                <dd>{formatUptime(stats.uptime_seconds)}</dd>
              </div>
              {stats.gpu.map((g) => (
                <div key={g.name} className="flex justify-between">
                  <dt className="text-base-content/50">GPU · {g.name}</dt>
                  <dd>
                    {g.utilization_percent != null
                      ? `${g.utilization_percent.toFixed(0)}%`
                      : 'available'}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="text-xs text-base-content/40">
              Collecting system stats…
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
