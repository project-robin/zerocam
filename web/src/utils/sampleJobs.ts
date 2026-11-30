export interface SampleJobMeta {
  title: string;
  parts: string;
  shows: string;
}

/** Plain-language labels for the sample RFQ folders shipped in `fixtures/`. */
export const SAMPLE_JOBS: Record<string, SampleJobMeta> = {
  rfq_simple_bracket: {
    title: 'Simple bracket',
    parts: '1 part',
    shows: 'Aluminium bracket with a pocket and six holes. Fastest run.',
  },
  rfq_brutal_assembly: {
    title: 'Mixed assembly',
    parts: '4 parts',
    shows: 'Mill, lathe and laser parts, plus a housing that cannot be machined.',
  },
  rfq_realworld_gauntlet: {
    title: 'Five-part RFQ pack',
    parts: '5 parts',
    shows: 'Valve body, pump shaft, brackets and an impeller hub that gets rejected.',
  },
  rfq_multipage_pdf: {
    title: 'Assembly with a PDF drawing pack',
    parts: 'Multi-part',
    shows: 'Tolerances and threads read from a multi-page drawing PDF.',
  },
  rfq_external_sample: {
    title: 'Public CAD models',
    parts: '2 parts',
    shows: 'Open-source STEP files from FreeCAD and OpenCASCADE.',
  },
};

export const SAMPLE_ORDER = [
  'rfq_simple_bracket',
  'rfq_brutal_assembly',
  'rfq_realworld_gauntlet',
  'rfq_multipage_pdf',
  'rfq_external_sample',
];

export function sampleTitle(id: string, fallback?: string): string {
  return SAMPLE_JOBS[id]?.title || fallback || id;
}
