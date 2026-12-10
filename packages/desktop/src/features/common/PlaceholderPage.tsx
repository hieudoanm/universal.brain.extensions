interface PlaceholderPageProps {
  title: string;
  phase: string;
}

export function PlaceholderPage({ title, phase }: PlaceholderPageProps) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2 p-8 text-center">
      <h1 className="text-base-content text-lg font-semibold">{title}</h1>
      <p className="text-base-content/50 text-sm">
        Scheduled for {phase}. See <code>PROMPT.md</code> for the full roadmap.
      </p>
    </div>
  );
}
