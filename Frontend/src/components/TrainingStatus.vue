<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import {
  Activity,
  Check,
  CircleAlert,
  Clock,
  Gauge,
  Images,
  Square,
  Upload,
  X,
  ChevronLeft,
  ChevronRight,
} from '@lucide/vue';
import type { TrainingResult, TrainingSampleSnapshot } from '../types';
import { parseTrainingProgress } from '../trainingProgress';

const props = defineProps<{
  result?: TrainingResult;
  error: string;
  active: boolean;
  stopping: boolean;
  publishingStep?: number | null;
  publishMessage?: string;
  publishError?: string;
}>();
defineEmits<{
  cancel: [];
  publishStep: [step: number];
}>();

const labels = {
  starting: 'Starting',
  running: 'Training',
  completed: 'Completed',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

const progress = computed(() =>
  props.result ? parseTrainingProgress(props.result) : null,
);

const snapshots = computed<TrainingSampleSnapshot[]>(() => {
  const list = props.result?.samples ?? [];
  return [...list].sort((a, b) => b.step - a.step);
});

const lightboxDialog = ref<HTMLDialogElement | null>(null);
const activeSnapshotStep = ref<number | null>(null);
const activeImageIndex = ref(0);

const activeSnapshot = computed(() =>
  snapshots.value.find((s) => s.step === activeSnapshotStep.value) ?? null,
);
const activeImage = computed(
  () => activeSnapshot.value?.images[activeImageIndex.value] ?? null,
);

function openPreview(step: number, index: number) {
  activeSnapshotStep.value = step;
  activeImageIndex.value = index;
  lightboxDialog.value?.showModal();
}

function closePreview() {
  lightboxDialog.value?.close();
}

function stepPreview(delta: number) {
  const images = activeSnapshot.value?.images ?? [];
  if (!images.length) return;
  activeImageIndex.value =
    (activeImageIndex.value + delta + images.length) % images.length;
}

function onDialogClick(event: MouseEvent) {
  if (event.target === lightboxDialog.value) closePreview();
}

watch(
  () => props.result?.trainingId,
  () => {
    if (lightboxDialog.value?.open) lightboxDialog.value.close();
  },
);
</script>
<template>
  <section v-if="result || error" class="card panel training-ready stack">
    <div class="spread">
      <div class="inline" aria-live="polite">
        <Activity />
        <h2>Training Status</h2>
        <span class="badge">
          {{
            result ? labels[result.status] : active ? 'Checking' : 'Not started'
          }}
        </span>
      </div>
      <button
        v-if="active"
        class="button outline"
        type="button"
        :disabled="stopping"
        @click="$emit('cancel')"
      >
        <Square />
        {{ stopping ? 'Stopping…' : 'Stop Training' }}
      </button>
    </div>

    <p v-if="error" class="error inline" role="alert">
      <CircleAlert />
      {{ error }}
    </p>
    <p v-if="error && active" class="muted">
      The job may still be running. Retrying the status check automatically.
    </p>

    <template v-if="result && progress">
      <div class="training-progress stack">
        <div class="spread">
          <div class="inline">
            <strong>{{ progress.phase }}</strong>
            <span v-if="progress.phaseDetail" class="muted">
              · {{ progress.phaseDetail }}
            </span>
          </div>
          <span class="training-step-count">
            <template v-if="progress.step !== null && progress.totalSteps > 0">
              {{ progress.step }} / {{ progress.totalSteps }} steps
              <span v-if="progress.percent !== null" class="muted">
                ({{ progress.percent }}%)
              </span>
            </template>
            <template v-else-if="progress.totalSteps > 0">
              0 / {{ progress.totalSteps }} steps
            </template>
          </span>
        </div>

        <progress
          v-if="progress.isIndeterminate"
          aria-label="Training setup progress"
        />
        <progress
          v-else
          :value="progress.step ?? 0"
          :max="progress.totalSteps || 1"
          aria-label="Training step progress"
        />

        <div class="training-metrics">
          <div class="metric-tile">
            <span class="metric-label inline">
              <Clock :size="14" />
              Time Left
            </span>
            <strong class="metric-value">
              {{
                result.status === 'completed'
                  ? 'Done'
                  : progress.remainingText
                    ? `~${progress.remainingText}`
                    : result.status === 'running'
                      ? 'Estimating…'
                      : '—'
              }}
            </strong>
            <span v-if="progress.finishClockText" class="metric-sub muted">
              Finishes ~{{ progress.finishClockText }}
            </span>
          </div>

          <div class="metric-tile">
            <span class="metric-label">Elapsed</span>
            <strong class="metric-value">
              {{ progress.elapsedText ?? '—' }}
            </strong>
            <span
              v-if="progress.nextSnapshotStep !== null"
              class="metric-sub muted"
            >
              Next snapshot: step {{ progress.nextSnapshotStep }}
            </span>
          </div>

          <div class="metric-tile">
            <span class="metric-label inline">
              <Gauge :size="14" />
              Speed
            </span>
            <strong class="metric-value">
              {{ progress.speedText ?? '—' }}
            </strong>
            <span v-if="result.settings?.resolution" class="metric-sub muted">
              {{ result.settings.resolution }}px · rank
              {{ result.settings.loraRank }}
            </span>
          </div>

          <div class="metric-tile">
            <span class="metric-label">Loss</span>
            <strong class="metric-value">
              {{ progress.lossText ?? '—' }}
            </strong>
            <span v-if="progress.lrText" class="metric-sub muted">
              LR {{ progress.lrText }}
            </span>
          </div>
        </div>
      </div>

      <p class="muted">
        {{ result.name }} · {{ result.imageCount }} images ·
        {{ result.steps }} steps requested
      </p>
      <p v-if="result.message" role="status">{{ result.message }}</p>
      <p v-if="result.loraPath" class="local-path">
        <strong>Saved LoRA:</strong>
        {{ result.loraPath }}
      </p>

      <div v-if="snapshots.length" class="training-snapshots stack">
        <div class="inline">
          <Images :size="16" />
          <h3>Preview Snapshots</h3>
        </div>
        <p v-if="publishMessage" class="notice" role="status">
          {{ publishMessage }}
        </p>
        <p v-if="publishError" class="error inline" role="alert">
          <CircleAlert :size="16" />
          {{ publishError }}
        </p>
        <div
          v-for="snapshot in snapshots"
          :key="snapshot.step"
          class="snapshot-group stack"
        >
          <div class="spread">
            <div class="inline">
              <strong>Snapshot of step {{ snapshot.step }}</strong>
              <span class="muted">
                · {{ snapshot.images.length }}
                {{ snapshot.images.length === 1 ? 'image' : 'images' }}
              </span>
            </div>
            <span
              v-if="snapshot.publishedLoraId"
              class="badge inline"
              :title="`Published as ${snapshot.publishedLoraId}`"
            >
              <Check :size="14" />
              Published
            </span>
            <button
              v-else-if="snapshot.checkpointAvailable"
              type="button"
              class="button outline snapshot-publish-btn"
              :disabled="publishingStep !== null"
              @click="$emit('publishStep', snapshot.step)"
            >
              <Upload :size="14" />
              {{
                publishingStep === snapshot.step
                  ? 'Publishing…'
                  : 'Use this checkpoint'
              }}
            </button>
          </div>
          <div class="snapshot-grid">
            <button
              v-for="(image, idx) in snapshot.images"
              :key="image.filename"
              type="button"
              class="snapshot-thumb"
              :aria-label="`Open snapshot of step ${snapshot.step}, preview ${idx + 1}`"
              @click="openPreview(snapshot.step, idx)"
            >
              <img
                :src="image.url"
                :alt="`Snapshot of step ${snapshot.step} preview ${idx + 1}`"
                loading="lazy"
              />
            </button>
          </div>
        </div>
      </div>
      <p
        v-else-if="result.status === 'running' && progress.nextSnapshotStep !== null"
        class="muted"
      >
        Preview snapshots will appear here automatically — first snapshot at
        step {{ progress.nextSnapshotStep }}.
      </p>

      <details class="training-details">
        <summary>Job Details &amp; Paths</summary>
        <div class="stack" style="margin-top: 8px">
          <p class="muted local-path">Job: {{ result.trainingId }}</p>
          <p class="local-path">
            <strong>Dataset:</strong>
            {{ result.datasetPath }}
          </p>
          <p class="local-path">
            <strong>Output folder:</strong>
            {{ result.outputPath }}
          </p>
        </div>
      </details>

      <details v-if="result.logs" :open="result.status === 'failed'">
        <summary>Training Logs</summary>
        <pre class="training-logs">{{ result.logs }}</pre>
      </details>
    </template>
  </section>

  <dialog
    ref="lightboxDialog"
    class="snapshot-lightbox"
    aria-label="Preview snapshot"
    @click="onDialogClick"
  >
    <div v-if="activeSnapshot && activeImage" class="stack">
      <div class="spread">
        <strong>
          Snapshot of step {{ activeSnapshot.step }} · Preview
          {{ activeImageIndex + 1 }} of {{ activeSnapshot.images.length }}
        </strong>
        <button
          type="button"
          class="button outline icon-button"
          aria-label="Close preview"
          @click="closePreview"
        >
          <X :size="16" />
        </button>
      </div>
      <img
        class="snapshot-lightbox-img"
        :src="activeImage.url"
        :alt="`Snapshot of step ${activeSnapshot.step} preview ${activeImageIndex + 1}`"
      />
      <div v-if="activeSnapshot.images.length > 1" class="spread">
        <button
          type="button"
          class="button outline"
          @click="stepPreview(-1)"
        >
          <ChevronLeft :size="16" />
          Previous
        </button>
        <button
          type="button"
          class="button outline"
          @click="stepPreview(1)"
        >
          Next
          <ChevronRight :size="16" />
        </button>
      </div>
    </div>
  </dialog>
</template>
