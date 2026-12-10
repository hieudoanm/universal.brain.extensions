import { create } from 'zustand';
import { persist } from 'zustand/middleware';

interface SettingsState {
  theme: 'studio';
  telemetryOptIn: boolean;
  defaultModelSize: string;
  setDefaultModelSize: (v: string) => void;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      theme: 'studio',
      telemetryOptIn: false,
      defaultModelSize: 'tiny',
      setDefaultModelSize: (v) => set({ defaultModelSize: v }),
    }),
    { name: 'ubx-settings' }
  )
);
