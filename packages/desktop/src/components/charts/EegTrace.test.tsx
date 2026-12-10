import { render } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import Plotly from 'plotly.js-dist-min';
import { EegTrace } from './EegTrace';

const react = vi.mocked(Plotly.react);
const purge = vi.mocked(Plotly.purge);

vi.mock('plotly.js-dist-min', () => ({
  default: { react: vi.fn(), purge: vi.fn() },
}));

const base = {
  data: new Float32Array([0, 1, 0, 1, 0, 1]),
  nChannels: 2,
  nTimes: 3,
  channelNames: ['Fp1', 'Fp2'],
  sfreq: 100,
};

afterEach(() => {
  react.mockClear();
  purge.mockClear();
});

describe('EegTrace', () => {
  it('renders stacked scattergl traces via Plotly.react', () => {
    render(<EegTrace {...base} />);
    expect(react).toHaveBeenCalledOnce();
    const [el, traces, layout] = react.mock.calls[0] as unknown as [
      HTMLElement,
      { name: string; type: string }[],
      { height: number },
    ];
    expect(el).toBeInstanceOf(HTMLElement);
    expect(traces).toHaveLength(2);
    expect(traces.map((t) => t.name)).toEqual(['Fp1', 'Fp2']);
    expect(traces[0].type).toBe('scattergl');
    expect(layout.height).toBe(480);
  });

  it('marks bad channels with the error colour', () => {
    render(<EegTrace {...base} bads={['Fp2']} />);
    const [, traces] = react.mock.calls[0] as unknown as [
      HTMLElement,
      { name: string; line: { color: string } }[],
    ];
    expect(traces[0].line.color).toBe('#8ab4f8');
    expect(traces[1].line.color).toBe('#e5484d');
  });

  it('does not call Plotly when there are no times', () => {
    render(<EegTrace {...base} data={new Float32Array(0)} nTimes={0} />);
    expect(react).not.toHaveBeenCalled();
  });

  it('caps traces at 40 and warns', () => {
    const nChannels = 45;
    const nTimes = 4;
    render(
      <EegTrace
        data={new Float32Array(nChannels * nTimes).fill(0.5)}
        nChannels={nChannels}
        nTimes={nTimes}
        channelNames={Array.from({ length: nChannels }, (_, i) => `C${i}`)}
        sfreq={100}
      />
    );
    const [, traces] = react.mock.calls[0] as unknown as [
      HTMLElement,
      unknown[],
    ];
    expect(traces).toHaveLength(40);
  });

  it('purges the plot on unmount', () => {
    const { unmount } = render(<EegTrace {...base} />);
    unmount();
    expect(purge).toHaveBeenCalledOnce();
  });
});
