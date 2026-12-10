import { useApplicationStore } from '../../stores/applicationStore';
import { useJobStore } from '../../stores/jobStore';

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1
  );
  return `${(bytes / 1024 ** i).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

export function StatusBar() {
  const health = useApplicationStore((s) => s.health);
  const stats = useApplicationStore((s) => s.stats);
  const activeCount = useJobStore((s) => s.activeJobs().length);

  const healthColor =
    health?.status === 'ready'
      ? 'bg-success'
      : health?.status === 'starting'
        ? 'bg-warning'
        : health?.status === 'error'
          ? 'bg-error'
          : 'bg-neutral';

  return (
    <footer className="flex h-7 shrink-0 items-center gap-4 border-t border-base-300 bg-base-200 px-3 text-[11px] text-base-content/60">
      <span className="flex items-center gap-1.5">
        <span className={`h-1.5 w-1.5 rounded-full ${healthColor}`} />
        Engine {health?.status ?? '…'}
      </span>
      {activeCount > 0 && (
        <span>
          {activeCount} job{activeCount === 1 ? '' : 's'} running
        </span>
      )}
      {health?.accelerator?.cuda && <span className="text-success">CUDA</span>}
      {!health?.accelerator?.cuda && health?.accelerator?.mps && (
        <span className="text-success">MPS</span>
      )}
      <span className="ml-auto flex items-center gap-4">
        {stats && (
          <>
            <span>CPU {stats.cpu_percent.toFixed(0)}%</span>
            <span>
              MEM {formatBytes(stats.memory_used_bytes)} /{' '}
              {formatBytes(stats.memory_total_bytes)}
            </span>
            <span>
              DISK {formatBytes(stats.disk_used_bytes)} /{' '}
              {formatBytes(stats.disk_total_bytes)}
            </span>
          </>
        )}
        {health?.python_version && <span>Python {health.python_version}</span>}
      </span>
    </footer>
  );
}
