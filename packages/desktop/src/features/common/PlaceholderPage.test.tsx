import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { PlaceholderPage } from './PlaceholderPage';

describe('PlaceholderPage', () => {
  it('renders title and phase', () => {
    render(<PlaceholderPage title="Datasets" phase="Phase 2" />);
    expect(screen.getByText('Datasets')).toBeInTheDocument();
    expect(screen.getByText(/Phase 2/)).toBeInTheDocument();
  });
});
