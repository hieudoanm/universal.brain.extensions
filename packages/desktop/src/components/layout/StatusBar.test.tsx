import { render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { useApplicationStore } from '../../stores/applicationStore';
import { useJobStore } from '../../stores/jobStore';
import type { Job, SystemStats, WorkerHealth } from '../../types';
import { StatusBar } from './StatusBar';

const health = (over: Partial<WorkerHealth> = {}): WorkerHealth => ({
  status: 'ready',
  python_version: '3.13.0',
  packages: {},
  detail: null,
  ...over,
});

const stats: SystemStats = {
  cpu_percent: 12.4,
  memory_used_bytes: 1024 ** 3,
  memory_total_bytes: 2 * 1024 ** 3,
  gpu: [],
  disk_used_bytes: 500 * 1024 ** 2,
  disk_total_bytes: 1024 ** 3,
  uptime_seconds: 60,
};

const job = (id: string, state: Job['state']): Job => ({
  id,
  kind: 'k',
  label: id,
  state,
  progress: null,
  detail: null,
  started_at: null,
  finished_at: null,
  error: null,
});

beforeEach(() => {
  useApplicationStore.setState({
    health: null,
    stats: null,
    sidebarCollapsed: false,
  });
  useJobStore.setState({ jobs: {} });
});

describe('StatusBar', () => {
  it('shows a placeholder when health is unknown', () => {
    render(<StatusBar />);
    expect(screen.getByText('Engine …')).toBeInTheDocument();
  });

  it('shows health status and python version', () => {
    useApplicationStore.setState({ health: health({ status: 'degraded' }) });
    render(<StatusBar />);
    expect(screen.getByText('Engine degraded')).toBeInTheDocument();
    expect(screen.getByText('Python 3.13.0')).toBeInTheDocument();
  });

  it('shows CUDA and MPS badges', () => {
    useApplicationStore.setState({
      health: health({ accelerator: { cuda: true, cuda_devices: ['x'] } }),
    });
    render(<StatusBar />);
    expect(screen.getByText('CUDA')).toBeInTheDocument();
  });

  it('shows MPS when cuda is absent', () => {
    useApplicationStore.setState({
      health: health({ accelerator: { mps: true } }),
    });
    render(<StatusBar />);
    expect(screen.getByText('MPS')).toBeInTheDocument();
  });

  it('counts active jobs only', () => {
    useJobStore.setState({
      jobs: {
        a: job('a', 'running'),
        b: job('b', 'queued'),
        c: job('c', 'completed'),
      },
    });
    render(<StatusBar />);
    expect(screen.getByText('2 jobs running')).toBeInTheDocument();
  });

  it('singularises one job', () => {
    useJobStore.setState({ jobs: { a: job('a', 'running') } });
    render(<StatusBar />);
    expect(screen.getByText('1 job running')).toBeInTheDocument();
  });

  it('renders formatted system stats', () => {
    useApplicationStore.setState({ stats });
    render(<StatusBar />);
    expect(screen.getByText('CPU 12%')).toBeInTheDocument();
    expect(screen.getByText(/MEM 1\.0 GB \/ 2\.0 GB/)).toBeInTheDocument();
    expect(screen.getByText(/DISK 500\.0 MB \/ 1\.0 GB/)).toBeInTheDocument();
  });
});
