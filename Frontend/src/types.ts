export type ModelType = 'human' | 'item' | 'pet';
export interface ModelInfo {
  name: string;
  type: ModelType;
  characteristics: Record<string, string | number>;
}
export interface TrainingSettings {
  steps: number;
  loraRank: number;
  learningRate: number;
  batchSize: number;
  resolution: string;
  captionDropoutRate: number;
  optimizer: 'adamw8bit' | 'adamw';
  saveEvery: number;
  seed: number;
}
export function defaultSettings(
  saved: Partial<TrainingSettings> = {},
): TrainingSettings {
  return {
    steps: saved.steps ?? 1000,
    loraRank: saved.loraRank ?? 16,
    learningRate: saved.learningRate ?? 0.0001,
    batchSize: saved.batchSize ?? 1,
    resolution: saved.resolution ?? '512',
    captionDropoutRate: saved.captionDropoutRate ?? 0.05,
    optimizer: saved.optimizer ?? 'adamw8bit',
    saveEvery: saved.saveEvery ?? 250,
    seed: saved.seed ?? 42,
  };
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
  defaults: { steps: number };
  fixedSteps?: boolean;
}
export interface LocalLora {
  id: string;
  name: string;
  baseModelId: string;
  triggerWords: string[];
}
export interface ModelCatalog {
  models: LocalModel[];
  loras: LocalLora[];
  inferenceAvailable: boolean;
}
export interface GenerationSettings {
  prompt: string;
  strength: number;
  width: number;
  height: number;
  images: number;
  steps: number;
  seed: number | null;
}
export interface GeneratedImage {
  url: string;
  seed: number;
  width: number;
  height: number;
}
export interface GenerationResult {
  images: GeneratedImage[];
}
