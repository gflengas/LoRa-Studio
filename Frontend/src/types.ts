export type ModelType = 'human' | 'item' | 'pet';
export interface ModelInfo {
  name: string;
  type: ModelType;
  characteristics: Record<string, string | number>;
}
export interface TrainingSettings {
  steps: number;
  loraRank: number;
  loraAlpha: number | null;
  learningRate: number;
  lrScheduler: 'cosine' | 'constant' | 'linear';
  batchSize: number;
  gradientAccumulation: number;
  resolution: string;
  captionDropoutRate: number;
  optimizer: 'adamw8bit' | 'adamw';
  useEma: boolean;
  diffOutputPreservation: boolean;
  cacheTextEmbeddings: boolean;
  transformerOffloadPercent: number;
  lowVram: boolean;
  gradientCheckpointing: boolean;
  compileModel: boolean;
  skipFirstSample: boolean;
  sampleEvery: number | null;
  saveEvery: number;
  seed: number;
}
export function defaultSettings(
  saved: Partial<TrainingSettings> = {},
): TrainingSettings {
  return {
    steps: saved.steps ?? 1000,
    loraRank: saved.loraRank ?? 16,
    loraAlpha: saved.loraAlpha ?? null,
    learningRate: saved.learningRate ?? 0.0001,
    lrScheduler: saved.lrScheduler ?? 'constant',
    batchSize: saved.batchSize ?? 1,
    gradientAccumulation: saved.gradientAccumulation ?? 1,
    resolution: saved.resolution ?? '512',
    captionDropoutRate: saved.captionDropoutRate ?? 0.05,
    optimizer: saved.optimizer ?? 'adamw8bit',
    useEma: saved.useEma ?? false,
    diffOutputPreservation: saved.diffOutputPreservation ?? false,
    cacheTextEmbeddings: saved.cacheTextEmbeddings ?? true,
    transformerOffloadPercent: saved.transformerOffloadPercent ?? 0,
    lowVram: saved.lowVram ?? true,
    gradientCheckpointing: saved.gradientCheckpointing ?? true,
    compileModel: saved.compileModel ?? true,
    skipFirstSample: saved.skipFirstSample ?? true,
    sampleEvery: saved.sampleEvery ?? null,
    saveEvery: saved.saveEvery ?? 250,
    seed: saved.seed ?? 42,
  };
}
export interface TrainingSampleImage {
  filename: string;
  url: string;
  promptIndex: number;
}
export interface TrainingSampleSnapshot {
  step: number;
  images: TrainingSampleImage[];
  checkpointAvailable?: boolean;
  publishedLoraId?: string | null;
}
export interface TrainingResult {
  status: 'starting' | 'running' | 'completed' | 'failed' | 'cancelled';
  trainingId: string;
  modelId: string;
  name: string;
  modelType?: ModelType;
  settings?: TrainingSettings;
  imageCount: number;
  steps: number;
  datasetPath: string;
  outputPath: string;
  loraPath?: string;
  logs?: string;
  message?: string;
  samples?: TrainingSampleSnapshot[];
}
export interface TrainingModel {
  id: string;
  name: string;
}
export interface DatasetFolders {
  path: string;
  parent: string | null;
  folders: { name: string; path: string }[];
}

export interface CaptioningResult {
  captioningId: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  datasetPath: string;
  modelInfo: { name: string; type: ModelType; characteristics: string };
  overwrite: boolean;
  total: number;
  processed: number;
  generated: number;
  skipped: number;
  currentFile: string;
  message?: string;
}

export interface LocalModel {
  id: string;
  name: string;
  family?: string;
  defaults: { steps: number; guidance?: number };
  fixedSteps?: boolean;
}
export interface LocalLora {
  id: string;
  name: string;
  baseModelId: string;
  triggerWords: string[];
  createdAt?: string;
  sizeMb?: number;
  steps?: number;
  totalSteps?: number;
  resolution?: string;
  trainingId?: string;
  checkpointStep?: number;
}
export interface ModelCatalog {
  models: LocalModel[];
  loras: LocalLora[];
  inferenceAvailable: boolean;
}
export interface GenerationSettings {
  prompt: string;
  strength: number;
  guidance?: number | null;
  width: number;
  height: number;
  images: number;
  steps: number;
  seed: number | null;
}
export interface GeneratedImage {
  index?: number;
  url: string;
  seed: number;
  width: number;
  height: number;
}
export interface GenerationResult {
  images: GeneratedImage[];
  completedCount?: number;
  totalCount?: number;
}
