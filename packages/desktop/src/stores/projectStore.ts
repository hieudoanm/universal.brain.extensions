import { create } from 'zustand';
import type { Project } from '../types';
import { createProject, listProjects } from '../services/backend';

interface ProjectState {
  projects: Project[];
  current: Project | null;
  loading: boolean;
  refresh: () => Promise<void>;
  create: (name: string, rootPath: string) => Promise<Project>;
  open: (project: Project) => void;
  close: () => void;
}

export const useProjectStore = create<ProjectState>((set, get) => ({
  projects: [],
  current: null,
  loading: false,
  refresh: async () => {
    set({ loading: true });
    try {
      set({ projects: await listProjects() });
    } finally {
      set({ loading: false });
    }
  },
  create: async (name, rootPath) => {
    const project = await createProject(name, rootPath);
    await get().refresh();
    set({ current: project });
    return project;
  },
  open: (project) => set({ current: project }),
  close: () => set({ current: null }),
}));
