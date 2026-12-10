import { create } from 'zustand';
import type { Job, JobState } from '../types';

interface JobStateStore {
  jobs: Record<string, Job>;
  upsert: (job: Job) => void;
  setState: (id: string, state: JobState, patch?: Partial<Job>) => void;
  remove: (id: string) => void;
  activeJobs: () => Job[];
}

export const useJobStore = create<JobStateStore>((set, get) => ({
  jobs: {},
  upsert: (job) => set((s) => ({ jobs: { ...s.jobs, [job.id]: job } })),
  setState: (id, state, patch) =>
    set((s) => {
      const job = s.jobs[id];
      if (!job) return s;
      return { jobs: { ...s.jobs, [id]: { ...job, ...patch, state } } };
    }),
  remove: (id) =>
    set((s) => {
      const { [id]: _dropped, ...rest } = s.jobs;
      return { jobs: rest };
    }),
  activeJobs: () =>
    Object.values(get().jobs).filter((j) =>
      ['queued', 'initialising', 'running', 'cancelling'].includes(j.state)
    ),
}));
