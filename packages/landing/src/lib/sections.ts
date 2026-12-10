export const DOC_SECTIONS: { id: string; label: string }[] = [
  { id: 'getting-started', label: 'Getting started' },
  { id: 'pipeline', label: 'Pipelines' },
  { id: 'adapters', label: 'Adapters' },
  { id: 'concepts', label: 'Concepts' },
  { id: 'guides', label: 'Guides' },
  { id: 'api-reference', label: 'API reference' },
  { id: 'studio', label: 'Studio' },
];

export const sectionLabel = (id: string): string => {
  return DOC_SECTIONS.find((s) => s.id === id)?.label ?? id;
};
