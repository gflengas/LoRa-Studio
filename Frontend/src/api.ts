import type {
  DatasetFolders,
  ModelInfo,
  TrainingSettings,
  TrainingResult,
  ModelCatalog,
  GenerationSettings,
  GenerationResult,
  CaptioningResult,
  TrainingModel,
} from './types';

const apiUrl = (import.meta.env.VITE_API_URL || '/api').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public code?: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, options: RequestInit): Promise<T> {
  const response = await fetch(`${apiUrl}${path}`, options);
  const data = await response.json().catch(() => null);
  if (!response.ok)
    throw new ApiError(
      data?.message || `Request failed (${response.status})`,
      response.status,
      data?.code,
    );
  if (!data) throw new Error('The server returned an empty response.');
  return data as T;
}

export interface GpuStatus {
  busy: boolean;
  operation?: 'captioning' | 'training' | 'inference';
  jobId?: string;
  phase?: string;
  message?: string;
}

export function fetchGpuStatus() {
  return request<GpuStatus>('/gpu', { method: 'GET' });
}

function serializeModelInfo(model: ModelInfo) {
  return {
    ...model,
    characteristics: Object.entries(model.characteristics)
      .filter(([, value]) => value !== '')
      .map(([key, value]) => `${key}: ${value}`)
      .join(', '),
  };
}

export async function startTraining(
  modelId: string,
  datasetPath: string,
  model: ModelInfo,
  settings: TrainingSettings,
) {
  return request<TrainingResult>('/training/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      modelId,
      modelInfo: serializeModelInfo(model),
      settings,
      datasetPath,
    }),
  });
}

export function fetchTrainingModels() {
  return request<{ models: TrainingModel[] }>('/training/models', {
    method: 'GET',
    signal: AbortSignal.timeout(15000),
  });
}

export function fetchTraining(id: string) {
  return request<TrainingResult>(`/training/${encodeURIComponent(id)}`, {
    method: 'GET',
    signal: AbortSignal.timeout(15000),
  });
}
export function cancelTraining(id: string) {
  return request<TrainingResult>(`/training/${encodeURIComponent(id)}/cancel`, {
    method: 'POST',
  });
}
export function publishTrainingCheckpoint(id: string, step: number) {
  return request<{
    status: string;
    step: number;
    loraId: string;
    loraPath: string;
    job: TrainingResult;
  }>(`/training/${encodeURIComponent(id)}/checkpoints/${step}/publish`, {
    method: 'POST',
  });
}
export function fetchDatasetFolders(path = '') {
  return request<DatasetFolders>(
    `/training/folders?path=${encodeURIComponent(path)}`,
    { method: 'GET', signal: AbortSignal.timeout(15000) },
  );
}

export function startCaptioning(
  datasetPath: string,
  model: ModelInfo,
  overwrite: boolean,
) {
  return request<CaptioningResult>('/captioning/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      datasetPath,
      modelInfo: serializeModelInfo(model),
      overwrite,
    }),
  });
}
export function fetchCaptioning(id: string) {
  return request<CaptioningResult>(`/captioning/${encodeURIComponent(id)}`, {
    method: 'GET',
    signal: AbortSignal.timeout(15000),
  });
}
export function cancelCaptioning(id: string) {
  return request<CaptioningResult>(
    `/captioning/${encodeURIComponent(id)}/cancel`,
    { method: 'POST' },
  );
}

function encodeLoraPath(id: string) {
  return id.split('/').map(encodeURIComponent).join('/');
}

export async function fetchModels() {
  return request<ModelCatalog>('/models', { method: 'GET' });
}
export function renameLora(id: string, name: string) {
  return request<{ status: string; id: string; name: string }>(
    `/loras/${encodeLoraPath(id)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    },
  );
}
export function deleteLora(id: string) {
  return request<{ status: string; id: string }>(
    `/loras/${encodeLoraPath(id)}`,
    { method: 'DELETE' },
  );
}
export async function generateImages(
  modelId: string,
  loraId: string,
  settings: GenerationSettings,
  onStatus?: (status: string) => void,
  onProgress?: (
    images: GenerationResult['images'],
    completedCount: number,
    totalCount: number,
  ) => void,
) {
  const job = await request<{ jobId: string; status: string }>('/inference', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ modelId, loraId: loraId || null, ...settings }),
  });
  onStatus?.('Queued');
  const deadline = Date.now() + 30 * 60 * 1000;
  while (Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    const result = await request<
      GenerationResult & {
        status: string;
        message?: string;
      }
    >(`/inference/${job.jobId}`, { method: 'GET' });
    const partial = result.images ?? [];
    const total = result.totalCount ?? settings.images;
    const completed = result.completedCount ?? partial.length;
    if (partial.length) {
      onProgress?.(partial, completed, total);
    }
    if (result.status === 'completed') return result;
    if (result.status === 'failed')
      throw new Error(result.message || 'Generation failed.');
    if (result.status === 'queued') {
      onStatus?.('Queued');
    } else if (total > 1) {
      onStatus?.(`Generating (${completed}/${total})`);
    } else {
      onStatus?.('Generating');
    }
  }
  throw new Error(
    'Stopped waiting after 30 minutes. The job may still be running in ComfyUI.',
  );
}
