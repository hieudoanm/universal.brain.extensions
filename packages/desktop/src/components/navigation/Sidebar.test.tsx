import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { NAV_ITEMS, Sidebar } from './Sidebar';

describe('Sidebar', () => {
  it('renders all nav items expanded', () => {
    render(
      <Sidebar
        collapsed={false}
        current="overview"
        onNavigate={vi.fn()}
        onToggle={vi.fn()}
      />
    );
    expect(screen.getByText('UNIVERSAL BRAIN')).toBeInTheDocument();
    for (const item of NAV_ITEMS) {
      expect(screen.getByText(item.label)).toBeInTheDocument();
    }
  });

  it('calls onNavigate with the item id', async () => {
    const onNavigate = vi.fn();
    render(
      <Sidebar
        collapsed={false}
        current="overview"
        onNavigate={onNavigate}
        onToggle={vi.fn()}
      />
    );
    await userEvent.click(screen.getByText('Model Laboratory'));
    expect(onNavigate).toHaveBeenCalledWith('models');
  });

  it('calls onToggle from the collapse button', async () => {
    const onToggle = vi.fn();
    render(
      <Sidebar
        collapsed={false}
        current="overview"
        onNavigate={vi.fn()}
        onToggle={onToggle}
      />
    );
    await userEvent.click(screen.getByTitle('Collapse sidebar'));
    expect(onToggle).toHaveBeenCalledOnce();
  });

  it('hides labels and shows titles when collapsed', () => {
    render(
      <Sidebar
        collapsed
        current="data"
        onNavigate={vi.fn()}
        onToggle={vi.fn()}
      />
    );
    expect(screen.queryByText('UNIVERSAL BRAIN')).not.toBeInTheDocument();
    expect(screen.queryByText('Data Explorer')).not.toBeInTheDocument();
    expect(screen.getByTitle('Expand sidebar')).toBeInTheDocument();
    expect(screen.getByTitle('Overview')).toBeInTheDocument();
  });
});
