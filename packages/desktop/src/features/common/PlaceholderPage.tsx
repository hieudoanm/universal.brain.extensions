interface PlaceholderPageProps {
  title: string;
  phase: string;
}

export function PlaceholderPage({ title, phase }: PlaceholderPageProps) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2 p-8 text-center">
      <h1 className="text-lg font-semibold text-base-content">{title}</h1>
      <p className="text-sm text-base-content/50">
        Scheduled for {phase}. See <code>PROMPT.md</code> for the full roadmap.
      </p>
    </div>
  );
}
