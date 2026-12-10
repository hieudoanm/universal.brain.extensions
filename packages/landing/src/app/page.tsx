import type { Metadata, NextPage } from 'next';
import Link from 'next/link';
import type { FC } from 'react';
import CTA from '@/components/molecules/CTA';
import Features from '@/components/molecules/Features';
import Hero from '@/components/molecules/Hero';
import SectionHead from '@/components/molecules/SectionHead';
import {
  PiBrain,
  PiChartLine,
  PiCpu,
  PiFlask,
  PiGithubLogo,
  PiShieldCheck,
  PiWaveform,
} from 'react-icons/pi';

export const metadata: Metadata = {
  alternates: { canonical: '/' },
};

const GITHUB = 'https://github.com/hieudoanm/universal.brain.extensions';

const FEATURES = [
  {
    icon: PiWaveform,
    title: 'Recordings in, insights out',
    body: 'Import EEG, MEG, iEEG, fMRI and fNIRS recordings in the formats MNE-Python already reads — the engine inspects, catalogs and previews them without manual conversion.',
  },
  {
    icon: PiWaveform,
    title: 'Live acquisition adapters',
    body: 'Stream EEG in real time from LSL, OpenBCI or any BrainFlow board — the same (channels, samples) interface feeds pipelines and future BCI decoding.',
  },
  {
    icon: PiBrain,
    title: 'One workbench, every workspace',
    body: 'Data Explorer, Brain Explorer, Model Laboratory, Experiment Studio, Visual Analytics and Research Reports — one project, one window, no context switching between tools.',
  },
  {
    icon: PiCpu,
    title: 'A real Python engine',
    body: 'Heavy scientific work runs in a supervised Python worker (torch, MNE, scikit-learn, universal-brain) over a private stdio protocol — the UI stays fast and never blocks on analysis.',
  },
  {
    icon: PiShieldCheck,
    title: 'Local-first, open source',
    body: 'Your data never leaves the machine. Tauri shell, Rust core, Python engine — the whole stack is auditable, and the CSP forbids remote connections entirely.',
  },
];

const STEPS = [
  {
    title: 'Create a project',
    body: 'Pick a folder — the project index, recordings catalog and outputs all live under it. Nothing is uploaded anywhere.',
    snippet: 'create_project → root_path/recordings/',
  },
  {
    title: 'Import recordings',
    body: 'Drop in .fif, .edf, .bdf, .vhdr, .set or .snirf files. The engine reads metadata and builds fast decimated previews for the UI.',
    snippet: 'datasets.import_file → datasets.preview → .npy',
  },
  {
    title: 'Analyse and report',
    body: 'Run models and experiments as tracked jobs with live progress events, then export findings to Research Reports.',
    snippet: 'engine_call → job events → report',
  },
];

const StepCard: FC<{ step: (typeof STEPS)[number]; index: number }> = ({
  step,
  index,
}) => (
  <article className="card border-base-300 bg-base-100 rounded-2xl border p-6">
    <span className="text-accent mb-2 block font-mono text-sm font-semibold">
      {String(index + 1).padStart(2, '0')}
    </span>
    <h3 className="text-base-content m-0 mb-2 text-lg font-bold">
      {step.title}
    </h3>
    <p className="text-base-content/60 text-sm">{step.body}</p>
    <code className="border-base-300 bg-base-200 text-base-content/60 mt-4 block overflow-x-auto rounded-lg border px-3 py-2 font-mono text-xs">
      {step.snippet}
    </code>
  </article>
);

const EngineCard: FC = () => (
  <div className="border-base-300 bg-base-100 mx-auto w-full max-w-sm rounded-2xl border shadow-xl">
    <div className="border-base-300 flex items-center gap-4 border-b px-5 py-4">
      <div className="bg-primary/10 text-primary flex h-12 w-12 items-center justify-center rounded-lg">
        <PiCpu className="h-6 w-6" />
      </div>
      <div className="min-w-0">
        <p className="text-base-content m-0 truncate text-base font-bold">
          universal_brain_engine.worker
        </p>
        <p className="text-base-content/50 m-0 truncate font-mono text-xs">
          engine · ready · py3.13
        </p>
      </div>
      <Link
        href="/docs/"
        className="text-primary ml-auto shrink-0 text-xs font-semibold">
        docs ↗
      </Link>
    </div>
    <div className="divide-base-300 divide-y">
      <div className="px-5 py-3">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-base-content/70 text-sm">
            datasets.inspect(recording.fif)
          </span>
          <span className="text-success text-sm font-semibold">200 OK</span>
        </div>
        <div className="bg-base-200 h-2 overflow-hidden rounded-full">
          <div className="bg-primary h-full w-full rounded-full" />
        </div>
        <p className="text-base-content/50 mt-1.5 mb-0 text-xs">
          sfreq 1000 Hz · 64 channels · 420 s
        </p>
      </div>
      <div className="px-5 py-3">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-base-content/70 text-sm">
            models.train(subject-04)
          </span>
          <span className="text-warning text-sm font-semibold">running</span>
        </div>
        <div className="bg-base-200 h-2 overflow-hidden rounded-full">
          <div className="bg-warning h-full w-2/3 rounded-full" />
        </div>
        <p className="text-base-content/50 mt-1.5 mb-0 text-xs">
          epoch 34/50 · loss 0.031
        </p>
      </div>
      <div className="flex items-center gap-3 px-5 py-3">
        <PiFlask className="text-base-content/40 h-4 w-4" />
        <span className="text-base-content/70 text-sm">
          torch · mne · sklearn ready
        </span>
        <span className="text-success ml-auto text-xs font-semibold">
          stdio
        </span>
      </div>
    </div>
  </div>
);

const HomePage: NextPage = () => (
  <main>
    <Hero
      title="Open extensions for the Universal Brain Model."
      description="Universal Brain Extensions is an extensible neuroscience analysis platform built on Meta's Universal Brain Model — a reproducible scientific pipeline (Python SDK + CLI), live EEG acquisition adapters (LSL, OpenBCI, BrainFlow), and Studio, a local-first desktop workbench for exploring, configuring and reporting on experiments."
      primary={{ label: 'Download Studio', href: '/downloads/' }}
      secondary={{ label: 'View source', href: GITHUB, external: true }}
      stats={[
        { value: '5', label: 'neuro modalities' },
        { value: '4', label: 'extensions' },
        { value: 'OSS', label: 'open source' },
      ]}>
      <EngineCard />
    </Hero>

    <section id="features" className="bg-base-200 py-20">
      <div className="mx-auto w-full max-w-6xl px-5">
        <Features
          title="What it does"
          description="From raw recordings to publication-ready reports — the app owns the workflow so the science stays in one place."
          features={FEATURES}
        />
      </div>
    </section>

    <section id="how-it-works" className="py-20">
      <div className="mx-auto w-full max-w-6xl px-5">
        <SectionHead
          title="How it works"
          description="A React shell in a Tauri window talks to a supervised Python worker over a private stdio protocol. No ports, no accounts, no data leaving your machine."
        />
        <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {STEPS.map((step, i) => (
            <StepCard key={step.title} step={step} index={i} />
          ))}
        </div>
      </div>
    </section>

    <section className="py-20">
      <div className="mx-auto w-full max-w-3xl px-5">
        <div className="card border-base-300 bg-base-100 rounded-2xl border p-6 text-center">
          <div className="bg-accent/10 text-accent mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-lg">
            <PiChartLine className="h-6 w-6" />
          </div>
          <h3 className="text-base-content m-0 mb-2 text-lg font-bold">
            Built on Meta&apos;s Universal Brain Model
          </h3>
          <p className="text-base-content/60 mx-auto mb-4 max-w-md text-sm">
            One encoder for EEG, MEG, iEEG, fMRI and fNIRS — trained on 113,000
            hours of recordings and first on every device of NeuralBench. The
            scientific pipeline runs it reproducibly from Python or the CLI;
            Studio is the interactive workbench on top — wired together in
            Python, Rust and TypeScript.
          </p>
          <div className="flex items-center justify-center gap-3">
            <a
              href="https://aidemos.atmeta.com/universal-brain/blog/"
              target="_blank"
              rel="noreferrer"
              className="btn btn-outline btn-sm">
              About the model ↗
            </a>
            <Link href="/docs/" className="btn btn-outline btn-sm">
              Read the docs
            </Link>
            <a
              href={GITHUB}
              target="_blank"
              rel="noreferrer"
              className="btn btn-ghost btn-sm gap-2">
              <PiGithubLogo className="h-4 w-4" />
              Source
            </a>
          </div>
        </div>
      </div>
    </section>

    <CTA
      title="Your recordings deserve a proper workbench."
      description="Install Studio for the interactive workbench — or drive the same reproducible pipeline from Python with universal-brain-flow."
      primary={{ label: 'Get the app', href: '/downloads/' }}
      secondary={{ label: 'Read the docs', href: '/docs/' }}
    />
  </main>
);

export default HomePage;
