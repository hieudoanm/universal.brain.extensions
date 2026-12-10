import { beforeEach, describe, expect, it } from 'vitest';
import { useSettingsStore } from './settingsStore';

describe('useSettingsStore', () => {
  beforeEach(() => {
    useSettingsStore.setState({
      theme: 'studio',
      telemetryOptIn: false,
      defaultModelSize: 'tiny',
    });
    localStorage.clear();
  });

  it('has safe defaults', () => {
    const s = useSettingsStore.getState();
    expect(s.theme).toBe('studio');
    expect(s.telemetryOptIn).toBe(false);
    expect(s.defaultModelSize).toBe('tiny');
  });

  it('setDefaultModelSize updates the value', () => {
    useSettingsStore.getState().setDefaultModelSize('large');
    expect(useSettingsStore.getState().defaultModelSize).toBe('large');
  });

  it('persists to localStorage under ubx-settings', () => {
    useSettingsStore.getState().setDefaultModelSize('medium');
    const raw = localStorage.getItem('ubx-settings');
    expect(raw).toBeTruthy();
    expect(JSON.parse(raw!).state.defaultModelSize).toBe('medium');
  });
});
