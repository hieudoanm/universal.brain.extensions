import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { PiStar } from 'react-icons/pi';

import Features from './Features';

const FEATURES = [
  { icon: PiStar, title: 'Feature one', body: 'First body' },
  { icon: PiStar, title: 'Feature two', body: 'Second body' },
];

describe('Features', () => {
  it('renders title, description and every feature', () => {
    render(
      <Features
        title="What it does"
        description="A summary"
        features={FEATURES}
      />
    );
    expect(screen.getByRole('heading', { name: 'What it does' })).toBeTruthy();
    expect(screen.getByText('A summary')).toBeTruthy();
    expect(screen.getByText('Feature one')).toBeTruthy();
    expect(screen.getByText('First body')).toBeTruthy();
    expect(screen.getByText('Feature two')).toBeTruthy();
    expect(screen.getByText('Second body')).toBeTruthy();
  });
});
