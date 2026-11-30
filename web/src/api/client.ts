import type {
  CompileManifest,
  DeviationHeatmapData,
  FaiPlan,
  FixturesResponse,
  HealthResponse,
  PostProcessorId,
  SetupSheetData,
} from '../types/manifest';

const API_BASE = '/api';

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && typeof body === 'object') {
        detail =
          (body as { detail?: string; error?: string; message?: string }).detail ||
          (body as { error?: string }).error ||
          (body as { message?: string }).message ||
          detail;
      }
    } catch {
      try {
        const text = await res.text();
        if (text) detail = text;
      } catch {
        // ignore text parse error
      }
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { signal });
  return handleResponse<HealthResponse>(res);
}

export async function fetchFixtures(signal?: AbortSignal): Promise<FixturesResponse> {
  const res = await fetch(`${API_BASE}/fixtures`, { signal });
  return handleResponse<FixturesResponse>(res);
}

export async function compileFixture(
  fixtureId: string,
  postProcessor: PostProcessorId = 'fanuc',
  useDrex = true,
  signal?: AbortSignal
): Promise<CompileManifest> {
  const res = await fetch(`${API_BASE}/compile`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fixture: fixtureId, post_processor: postProcessor, use_drex: useDrex }),
    signal,
  });
  return handleResponse<CompileManifest>(res);
}

export async function compileUploadedFiles(
  files: File[],
  rfqName?: string,
  postProcessor: PostProcessorId = 'fanuc',
  useDrex = true,
  signal?: AbortSignal
): Promise<CompileManifest> {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file, file.name);
  }
  if (rfqName) {
    formData.append('rfq_name', rfqName);
  }
  formData.append('post_processor', postProcessor);
  formData.append('use_drex', useDrex ? 'true' : 'false');
  const res = await fetch(`${API_BASE}/compile`, {
    method: 'POST',
    body: formData,
    signal,
  });
  return handleResponse<CompileManifest>(res);
}

export function resolveArtifactUrl(
  jobId: string,
  pathOrUrl: string,
  manifestFiles?: Array<{ name: string; url: string }>
): string {
  if (!pathOrUrl) return '';
  if (
    pathOrUrl.startsWith('http://') ||
    pathOrUrl.startsWith('https://') ||
    pathOrUrl.startsWith('/api/')
  ) {
    return pathOrUrl;
  }

  const normalized = pathOrUrl.replace(/\\/g, '/').replace(/^\/+/, '');
  const baseName = normalized.split('/').pop() || normalized;

  if (manifestFiles && manifestFiles.length > 0) {
    const matched =
      manifestFiles.find((f) => f.name === normalized || f.name === baseName) ||
      manifestFiles.find((f) => f.url.endsWith(`/${baseName}`));
    if (matched?.url) {
      return matched.url.startsWith('/api/') || matched.url.startsWith('http')
        ? matched.url
        : `/api/artifacts/${encodeURIComponent(jobId)}/${matched.url.replace(/^\/+/, '')}`;
    }
  }

  if (jobId && normalized.includes(`${jobId}/`)) {
    const afterJob = normalized.split(`${jobId}/`).slice(1).join(`${jobId}/`);
    return `/api/artifacts/${encodeURIComponent(jobId)}/${afterJob}`;
  }

  return `/api/artifacts/${encodeURIComponent(jobId)}/${baseName}`;
}

export async function fetchArtifactJson<T>(
  jobId: string,
  pathOrUrl: string,
  manifestFiles?: Array<{ name: string; url: string }>,
  signal?: AbortSignal
): Promise<T> {
  const url = resolveArtifactUrl(jobId, pathOrUrl, manifestFiles);
  if (!url) {
    throw new Error('Artifact URL could not be resolved');
  }
  const res = await fetch(url, { signal });
  return handleResponse<T>(res);
}

export async function fetchDeviationHeatmap(
  jobId: string,
  pathOrUrl: string,
  manifestFiles?: Array<{ name: string; url: string }>,
  signal?: AbortSignal
): Promise<DeviationHeatmapData> {
  return fetchArtifactJson<DeviationHeatmapData>(jobId, pathOrUrl, manifestFiles, signal);
}

export async function fetchFaiPlan(
  jobId: string,
  pathOrUrl: string,
  manifestFiles?: Array<{ name: string; url: string }>,
  signal?: AbortSignal
): Promise<FaiPlan> {
  return fetchArtifactJson<FaiPlan>(jobId, pathOrUrl, manifestFiles, signal);
}

export async function fetchSetupSheetJson(
  jobId: string,
  pathOrUrl: string,
  manifestFiles?: Array<{ name: string; url: string }>,
  signal?: AbortSignal
): Promise<SetupSheetData> {
  return fetchArtifactJson<SetupSheetData>(jobId, pathOrUrl, manifestFiles, signal);
}
