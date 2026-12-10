import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { CommandPalette } from './CommandPalette';

function LocationProbe() {
  const loc = useLocation();
  return <div data-testid="loc">{loc.pathname}</div>;
}

function setup(open = true) {
  const onClose = vi.fn();
  const onRestartEngine = vi.fn();
  render(
    <MemoryRouter initialEntries={['/']}>
      <CommandPalette
        open={open}
        onClose={onClose}
        onRestartEngine={onRestartEngine}
      />
      <LocationProbe />
    </MemoryRouter>
  );
  return { onClose, onRestartEngine };
}

describe('CommandPalette', () => {
  it('renders nothing when closed', () => {
    setup(false);
    expect(
      screen.queryByPlaceholderText('Type a command…')
    ).not.toBeInTheDocument();
  });

  it('lists navigation commands and the engine command', () => {
    setup();
    expect(screen.getByText('Go to Overview')).toBeInTheDocument();
    expect(screen.getByText('Go to Model Laboratory')).toBeInTheDocument();
    expect(screen.getByText('Restart Python engine')).toBeInTheDocument();
  });

  it('filters commands by query', async () => {
    setup();
    await userEvent.type(
      screen.getByPlaceholderText('Type a command…'),
      'reports'
    );
    expect(screen.getByText('Go to Research Reports')).toBeInTheDocument();
    expect(screen.queryByText('Go to Overview')).not.toBeInTheDocument();
  });

  it('shows an empty state for no matches', async () => {
    setup();
    await userEvent.type(
      screen.getByPlaceholderText('Type a command…'),
      'zzzz'
    );
    expect(screen.getByText('No matching commands')).toBeInTheDocument();
  });

  it('Escape closes', async () => {
    const { onClose } = setup();
    await userEvent.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledOnce();
  });

  it('Enter runs the highlighted command and closes', async () => {
    const { onClose } = setup();
    await userEvent.keyboard('{Enter}');
    expect(onClose).toHaveBeenCalledOnce();
    expect(screen.getByTestId('loc')).toHaveTextContent('/');
  });

  it('arrow keys move the highlight before Enter', async () => {
    const { onClose } = setup();
    // First command is "Go to Overview" (path /); move down to "Go to Data Explorer" (/data)
    await userEvent.keyboard('{ArrowDown}{Enter}');
    expect(onClose).toHaveBeenCalledOnce();
    expect(screen.getByTestId('loc')).toHaveTextContent('/data');
  });

  it('clicking a command runs it and closes', async () => {
    const { onClose } = setup();
    await userEvent.click(screen.getByText('Restart Python engine'));
    expect(onClose).toHaveBeenCalledOnce();
  });

  it('clicking the backdrop closes', async () => {
    const { onClose } = setup();
    const overlay = screen
      .getByPlaceholderText('Type a command…')
      .closest('div.fixed');
    expect(overlay).not.toBeNull();
    await userEvent.click(overlay as HTMLElement);
    expect(onClose).toHaveBeenCalledOnce();
  });
});
