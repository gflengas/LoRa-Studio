import type { TrainingResult } from './types';

export interface ParsedTrainingProgress {
  phase: string;
  phaseDetail: string | null;
  step: number | null;
  totalSteps: number;
  percent: number | null;
  elapsedText: string | null;
  remainingText: string | null;
  finishClockText: string | null;
  speedText: string | null;
  lossText: string | null;
  lrText: string | null;
  nextSnapshotStep: number | null;
  isIndeterminate: boolean;
}

const TQDM_RE =
  /^\s*([^:\r\n]+?):\s+(\d+)%\|[^|]*\|\s*(\d+)\/(\d+)\s+\[([^<\]]+)<([^,\]]+),\s*([^,\]]+?)(?:,\s*lr:\s*([^\s\]]+)\s+loss:\s*([^\s\]]+))?\]/;

function parseDurationSeconds(raw: string | undefined): number | null {
  if (!raw) return null;
  const cleaned = raw.trim();
  if (!cleaned || cleaned.includes('?')) return null;
  const parts = cleaned.split(':').map((part) => Number(part));
  if (parts.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (parts.length === 2) return parts[0] * 60 + parts[1];
  if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
  return null;
}

function parseSecondsPerStep(rateRaw: string | undefined): number | null {
  if (!rateRaw) return null;
  const trimmed = rateRaw.trim();
  const sPerIt = trimmed.match(/^(\d+(?:\.\d+)?)\s*s\/it$/);
  if (sPerIt) return Number(sPerIt[1]);
  const itPerS = trimmed.match(/^(\d+(?:\.\d+)?)\s*it\/s$/);
  if (itPerS) {
    const rate = Number(itPerS[1]);
    return rate > 0 ? 1 / rate : null;
  }
  return null;
}

export function formatDuration(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return null;
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}h ${mins}m`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

function formatFinishClock(remainingSeconds: number | null): string | null {
  if (remainingSeconds === null || remainingSeconds <= 0) return null;
  const finish = new Date(Date.now() + remainingSeconds * 1000);
  return finish.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

function formatLoss(raw: string | undefined): string | null {
  if (!raw) return null;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return raw;
  return parsed.toFixed(3);
}

export function parseTrainingProgress(
  result: TrainingResult,
): ParsedTrainingProgress {
  const totalSteps = result.steps || result.settings?.steps || 0;
  const lines = (result.logs || '')
    .split(/\r\n|\r|\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  let step: number | null = null;
  let parsedTotal = totalSteps;
  let elapsedSec: number | null = null;
  let remainingSec: number | null = null;
  let speedText: string | null = null;
  let lrText: string | null = null;
  let lossText: string | null = null;

  let lastTrainingLineIdx = -1;
  let lastSampleProgress: { done: number; total: number; idx: number } | null =
    null;
  let lastLatentProgress: { done: number; total: number; idx: number } | null =
    null;
  let lastTextProgress: { done: number; total: number; idx: number } | null =
    null;
  let lastSaveIdx = -1;
  let compiledIdx = -1;
  let quantizingIdx = -1;
  let loadingIdx = -1;

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const match = line.match(TQDM_RE);
    if (match) {
      const label = match[1].trim();
      const done = Number(match[3]);
      const total = Number(match[4]);
      if (/^Caching latents/i.test(label)) {
        lastLatentProgress = { done, total, idx: i };
      } else if (/^Caching text embeddings/i.test(label)) {
        lastTextProgress = { done, total, idx: i };
      } else if (/^Generating (?:Samples|Images)/i.test(label)) {
        lastSampleProgress = { done, total, idx: i };
      } else {
        step = done;
        parsedTotal = total || totalSteps;
        elapsedSec = parseDurationSeconds(match[5]);
        const tqdmRemaining = parseDurationSeconds(match[6]);
        const rate = match[7]?.trim() || '';
        speedText = rate && !rate.includes('?') ? rate : speedText;
        const secPerStep = parseSecondsPerStep(rate);
        if (tqdmRemaining !== null) {
          remainingSec = tqdmRemaining;
        } else if (secPerStep !== null && parsedTotal > done) {
          remainingSec = (parsedTotal - done) * secPerStep;
        }
        lrText = match[8] || lrText;
        lossText = formatLoss(match[9]) || lossText;
        lastTrainingLineIdx = i;
      }
      continue;
    }

    if (/^Saving (at step|model|LoRA)/i.test(line) || /^Saved to /i.test(line)) {
      lastSaveIdx = i;
    } else if (
      /Compiled \d+ transformer block/i.test(line) ||
      /Skipping first sample/i.test(line)
    ) {
      compiledIdx = i;
    } else if (/Quantizing/i.test(line)) {
      quantizingIdx = i;
    } else if (/Loading (ZImage|transformer|VAE|assistant)/i.test(line)) {
      loadingIdx = i;
    }
  }

  let phase = 'Initializing training…';
  let phaseDetail: string | null = null;

  if (result.status === 'completed') {
    phase = 'Completed';
    if (parsedTotal > 0) step = parsedTotal;
    remainingSec = 0;
  } else if (result.status === 'cancelled') {
    phase = 'Cancelled';
  } else if (result.status === 'failed') {
    phase = 'Failed';
  } else if (result.status === 'starting') {
    phase = 'Starting container…';
  } else {
    // Active running job — pick the most recent phase observed in logs.
    if (
      lastSampleProgress &&
      lastSampleProgress.idx > lastTrainingLineIdx &&
      lastSampleProgress.done < lastSampleProgress.total
    ) {
      phase = 'Generating preview samples';
      phaseDetail = `${lastSampleProgress.done} / ${lastSampleProgress.total}`;
    } else if (
      lastSampleProgress &&
      lastSampleProgress.idx > lastTrainingLineIdx &&
      lastSampleProgress.idx >= lines.length - 3
    ) {
      phase = 'Generating preview samples';
      phaseDetail = `${lastSampleProgress.done} / ${lastSampleProgress.total}`;
    } else if (lastSaveIdx > lastTrainingLineIdx && lastSaveIdx >= lines.length - 4) {
      phase = 'Saving checkpoint…';
    } else if (lastTrainingLineIdx >= 0) {
      phase = 'Training';
    } else if (compiledIdx >= 0) {
      phase = 'Compiling model (first forward pass)';
      phaseDetail = 'Usually takes 1–2 min';
    } else if (lastTextProgress) {
      phase = 'Caching text embeddings';
      phaseDetail = `${lastTextProgress.done} / ${lastTextProgress.total}`;
    } else if (lastLatentProgress) {
      phase = 'Caching VAE latents';
      phaseDetail = `${lastLatentProgress.done} / ${lastLatentProgress.total}`;
    } else if (quantizingIdx >= 0) {
      phase = 'Quantizing model (FP8)…';
    } else if (loadingIdx >= 0) {
      phase = 'Loading base model…';
    }
  }

  const effectiveTotal = parsedTotal || totalSteps;
  const percent =
    result.status === 'completed'
      ? 100
      : step !== null && effectiveTotal > 0
        ? Math.min(100, Math.round((step / effectiveTotal) * 100))
        : null;

  const sampleEverySetting = result.settings?.sampleEvery;
  const sampleInterval =
    sampleEverySetting === 0
      ? null
      : (sampleEverySetting ?? result.settings?.saveEvery ?? null);
  let nextSnapshotStep: number | null = null;
  if (
    result.status === 'running' &&
    sampleInterval &&
    sampleInterval > 0 &&
    effectiveTotal > 0
  ) {
    const current = step ?? 0;
    if (current < effectiveTotal) {
      nextSnapshotStep = Math.min(
        effectiveTotal,
        (Math.floor(current / sampleInterval) + 1) * sampleInterval,
      );
    }
  }

  return {
    phase,
    phaseDetail,
    step,
    totalSteps: effectiveTotal,
    percent,
    elapsedText: formatDuration(elapsedSec),
    remainingText:
      result.status === 'running' && remainingSec !== null
        ? formatDuration(remainingSec)
        : null,
    finishClockText:
      result.status === 'running' ? formatFinishClock(remainingSec) : null,
    speedText,
    lossText,
    lrText,
    nextSnapshotStep,
    isIndeterminate:
      (result.status === 'starting' || result.status === 'running') &&
      percent === null,
  };
}
