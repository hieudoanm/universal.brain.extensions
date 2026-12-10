import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { NAV_ITEMS } from '../navigation/Sidebar';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onRestartEngine: () => void;
}

interface Command {
  id: string;
  label: string;
  hint?: string;
  run: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onRestartEngine,
}: CommandPaletteProps) {
  const navigate = useNavigate();
  const [query, setQuery] = useState('');
  const [index, setIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const commands = useMemo<Command[]>(
    () => [
      ...NAV_ITEMS.map((n) => ({
        id: `nav-${n.id}`,
        label: `Go to ${n.label}`,
        hint: n.path,
        run: () => navigate(n.path),
      })),
      {
        id: 'restart-engine',
        label: 'Restart Python engine',
        hint: 'engine',
        run: onRestartEngine,
      },
    ],
    [navigate, onRestartEngine]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands.filter(
      (c) =>
        c.label.toLowerCase().includes(q) || c.hint?.toLowerCase().includes(q)
    );
  }, [commands, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setIndex(0);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  useEffect(() => setIndex(0), [query]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setIndex((i) => Math.min(i + 1, filtered.length - 1));
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        setIndex((i) => Math.max(i - 1, 0));
      }
      if (e.key === 'Enter' && filtered[index]) {
        filtered[index].run();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, filtered, index, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 pt-[15vh]"
      onClick={onClose}>
      <div
        className="rounded-box border-base-300 bg-base-200 w-[28rem] overflow-hidden border shadow-2xl"
        onClick={(e) => e.stopPropagation()}>
        <input
          ref={inputRef}
          className="border-base-300 placeholder:text-base-content/40 w-full border-b bg-transparent px-3 py-2.5 text-sm outline-none"
          placeholder="Type a command…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <ul className="max-h-64 overflow-y-auto py-1">
          {filtered.map((c, i) => (
            <li key={c.id}>
              <button
                className={`flex w-full items-center justify-between px-3 py-1.5 text-left text-sm ${
                  i === index
                    ? 'bg-primary/15 text-primary'
                    : 'text-base-content/80'
                }`}
                onMouseEnter={() => setIndex(i)}
                onClick={() => {
                  c.run();
                  onClose();
                }}>
                <span>{c.label}</span>
                {c.hint && (
                  <span className="text-base-content/35 text-[11px]">
                    {c.hint}
                  </span>
                )}
              </button>
            </li>
          ))}
          {filtered.length === 0 && (
            <li className="text-base-content/40 px-3 py-2 text-sm">
              No matching commands
            </li>
          )}
        </ul>
        <div className="border-base-300 text-base-content/35 border-t px-3 py-1.5 text-[10px]">
          ↑↓ navigate · ↵ select · esc close
        </div>
      </div>
    </div>
  );
}
