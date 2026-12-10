import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';
import type { Data, Layout } from 'plotly.js-dist-min';

interface EegTraceProps {
  /** Row-major float32 samples: shape (n_channels, n_times). */
  data: Float32Array;
  nChannels: number;
  nTimes: number;
  channelNames: string[];
  /** Bad-channel names to render in the error colour. */
  bads?: string[];
  sfreq: number;
  height?: number;
}

const MAX_TRACES = 40;

/** Stacked offset trace plot for multichannel signals (EEG/MEG/iEEG). */
export function EegTrace({
  data,
  nChannels,
  nTimes,
  channelNames,
  bads = [],
  sfreq,
  height = 480,
}: EegTraceProps) {
  const ref = useRef<HTMLDivElement>(null);
  const shown = Math.min(nChannels, MAX_TRACES);

  useEffect(() => {
    const el = ref.current;
    if (!el || nTimes === 0) return;

    const times = new Float64Array(nTimes);
    const dt = 1 / sfreq;
    for (let i = 0; i < nTimes; i++) times[i] = i * dt;

    // Stack traces with per-channel offsets so traces don't overlap.
    const traces: Data[] = [];
    let offset = 0;
    for (let c = 0; c < shown; c++) {
      const row = data.subarray(c * nTimes, (c + 1) * nTimes);
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < nTimes; i++) {
        const v = row[i];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const span = max - min || 1;
      const scaled = new Float64Array(nTimes);
      for (let i = 0; i < nTimes; i++) {
        scaled[i] = offset + ((row[i] - min) / span) * span * 0.9;
      }
      offset += span * 1.1;
      const isBad = bads.includes(channelNames[c]);
      traces.push({
        type: 'scattergl',
        mode: 'lines',
        name: channelNames[c],
        x: times,
        y: scaled,
        line: { width: 1, color: isBad ? '#e5484d' : '#8ab4f8' },
        hovertemplate: `${channelNames[c]}<br>%{y:.3g}<extra></extra>`,
      });
    }

    const layout: Partial<Layout> = {
      height,
      margin: { l: 60, r: 10, t: 10, b: 40 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#9a9a9a', size: 10 },
      xaxis: { title: { text: 'Time (s)' }, gridcolor: '#2a2a2e' },
      yaxis: { showticklabels: false, gridcolor: '#2a2a2e' },
      showlegend: false,
      dragmode: 'pan',
    };
    const config = { displaylogo: false, responsive: true, scrollZoom: true };

    void Plotly.react(el, traces, layout, config);
    return () => {
      Plotly.purge(el);
    };
  }, [data, nChannels, nTimes, channelNames, bads, sfreq, shown, height]);

  return (
    <div>
      {nChannels > MAX_TRACES && (
        <p className="text-warning mb-1 text-[11px]">
          Showing first {MAX_TRACES} of {nChannels} preview channels — select
          fewer in the channel list for a cleaner view.
        </p>
      )}
      <div ref={ref} className="w-full" style={{ height }} />
    </div>
  );
}
