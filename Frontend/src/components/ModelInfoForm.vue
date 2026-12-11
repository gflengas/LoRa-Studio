<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue';
import { Folder, Play, Loader2, CircleHelp, RefreshCw } from '@lucide/vue';
import CharacteristicsForm from './CharacteristicsForm.vue';
import ImageGuidelines from './ImageGuidelines.vue';
import DatasetFolderPicker from './DatasetFolderPicker.vue';
import TrainingStatus from './TrainingStatus.vue';
import TrainingSettingsForm from './TrainingSettings.vue';
import { useGpu } from '../composables/useGpu';
import {
  ApiError,
  startTraining,
  fetchTraining,
  cancelTraining,
  publishTrainingCheckpoint,
  startCaptioning,
  fetchCaptioning,
  cancelCaptioning,
  fetchTrainingModels,
} from '../api';
import { defaultSettings } from '../types';
import type {
  ModelInfo,
  ModelType,
  TrainingSettings,
  TrainingResult,
  CaptioningResult,
  TrainingModel,
} from '../types';
const model = defineModel<ModelInfo>({ required: true });
const gpu = useGpu();
const { busy: gpuBusy, message: gpuMessage } = gpu;
const settings = defineModel<TrainingSettings>('settings', { required: true });
const guidelines = ref<InstanceType<typeof ImageGuidelines>>();
const folderPicker = ref<InstanceType<typeof DatasetFolderPicker>>();
const datasetPath = ref('');
const trainingModels = ref<TrainingModel[]>([]);
const trainingModelId = ref('');
const modelsLoading = ref(false);
const modelsError = ref('');
const canTrain = computed(
  () =>
    !modelsLoading.value &&
    trainingModels.value.some((model) => model.id === trainingModelId.value),
);
const busy = ref(false);
const stopping = ref(false);
const publishingStep = ref<number | null>(null);
const publishMessage = ref('');
const publishError = ref('');
const error = ref('');
const result = ref<TrainingResult>();
const jobId = ref('');
const captionResult = ref<CaptioningResult>();
const captionId = ref('');
const captionBusy = ref(false);
const captionStopping = ref(false);
const captionError = ref('');
const overwriteCaptions = ref(false);
const captionActive = computed(
  () =>
    captionBusy.value ||
    (!!captionId.value &&
      (!captionResult.value ||
        ['queued', 'running'].includes(captionResult.value.status))),
);
let captionTimer: ReturnType<typeof setTimeout> | undefined;
let captionRevision = 0;
const terminal = computed(
  () =>
    !!result.value &&
    ['completed', 'failed', 'cancelled'].includes(result.value.status),
);
const active = computed(() => !!jobId.value && !terminal.value);
const modelTypes: ModelType[] = ['human', 'item', 'pet'];
let timer: ReturnType<typeof setTimeout> | undefined;
let revision = 0;
let disposed = false;
async function refreshTrainingModels() {
  if (modelsLoading.value) return;
  modelsLoading.value = true;
  modelsError.value = '';
  try {
    const data = await fetchTrainingModels();
    if (!Array.isArray(data.models))
      throw new Error('Invalid training model catalog.');
    if (disposed) return;
    trainingModels.value = data.models;
    if (!data.models.some((model) => model.id === trainingModelId.value))
      trainingModelId.value = data.models[0]?.id || '';
  } catch (cause) {
    if (disposed) return;
    trainingModels.value = [];
    trainingModelId.value = '';
    modelsError.value =
      cause instanceof Error
        ? cause.message
        : 'Could not load training models.';
  } finally {
    modelsLoading.value = false;
  }
}
function rememberJob(id: string) {
  try {
    localStorage.setItem('local-training-id', id);
  } catch {
    /* Storage is optional. */
  }
}
function acceptResult(value: TrainingResult) {
  if (!result.value && !captionId.value) {
    trainingModelId.value = value.modelId;
    model.value.name = value.name;
    if (value.modelType) model.value.type = value.modelType;
    datasetPath.value = value.datasetPath;
    settings.value = defaultSettings(value.settings || { steps: value.steps });
  }
  result.value = value;
  jobId.value = value.trainingId;
  rememberJob(value.trainingId);
}
async function poll() {
  clearTimeout(timer);
  const id = jobId.value;
  const currentRevision = ++revision;
  if (!id || disposed || document.hidden) return;
  try {
    const status = await fetchTraining(id);
    if (disposed || revision !== currentRevision) return;
    acceptResult(status);
    error.value = '';
  } catch (cause) {
    if (disposed || revision !== currentRevision) return;
    error.value =
      cause instanceof Error
        ? cause.message
        : 'Could not read training status.';
    if (cause instanceof ApiError && cause.status === 404) {
      jobId.value = '';
      result.value = undefined;
      rememberJob('');
    }
  } finally {
    if (!disposed && revision === currentRevision && active.value && !document.hidden)
      timer = setTimeout(poll, 3000);
  }
}
async function submit() {
  if (busy.value || active.value || captionActive.value || !canTrain.value)
    return;
  if (!gpu.claim('training')) return;
  busy.value = true;
  error.value = '';
  result.value = undefined;
  jobId.value = '';
  rememberJob('');
  try {
    acceptResult(
      await startTraining(
        trainingModelId.value,
        datasetPath.value.trim(),
        {
          ...model.value,
          name: model.value.name.trim(),
          characteristics: { ...model.value.characteristics },
        },
        { ...settings.value },
      ),
    );
    captionId.value = '';
    rememberCaption('');
    try {
      localStorage.removeItem('local-captioning-draft');
    } catch {
      /* Storage is optional. */
    }
    void poll();
  } catch (cause) {
    error.value =
      cause instanceof Error ? cause.message : 'Failed to start training.';
  } finally {
    busy.value = false;
    await gpu.releaseClaim();
  }
}
async function cancel() {
  if (!active.value || stopping.value) return;
  stopping.value = true;
  clearTimeout(timer);
  ++revision;
  try {
    acceptResult(await cancelTraining(jobId.value));
    error.value = '';
  } catch (cause) {
    error.value =
      cause instanceof Error ? cause.message : 'Could not stop training.';
  } finally {
    stopping.value = false;
    if (active.value) timer = setTimeout(poll, 3000);
  }
}
async function publishStep(step: number) {
  if (!jobId.value || publishingStep.value !== null) return;
  publishingStep.value = step;
  publishError.value = '';
  publishMessage.value = '';
  try {
    const res = await publishTrainingCheckpoint(jobId.value, step);
    if (res.job) acceptResult(res.job);
    publishMessage.value = `Step ${step} published to Inference as ${res.loraId}. Refresh LoRAs in Inference to use it.`;
  } catch (cause) {
    publishError.value =
      cause instanceof Error
        ? cause.message
        : `Could not publish step ${step} checkpoint.`;
  } finally {
    publishingStep.value = null;
  }
}
function onVisibilityChange() {
  if (document.hidden) {
    clearTimeout(timer);
    clearTimeout(captionTimer);
    return;
  }
  if (active.value && jobId.value) void poll();
  if (captionActive.value && captionId.value) void pollCaptions();
}
watch(
  gpu.activeTrainingId,
  (liveId) => {
    if (!liveId || liveId === jobId.value) return;
    jobId.value = liveId;
    rememberJob(liveId);
    result.value = undefined;
    error.value = '';
    void poll();
  },
  { immediate: true },
);
watch(
  gpu.activeCaptioningId,
  (liveId) => {
    if (!liveId || liveId === captionId.value) return;
    captionId.value = liveId;
    rememberCaption(liveId);
    captionResult.value = undefined;
    captionError.value = '';
    void pollCaptions();
  },
  { immediate: true },
);
function rememberCaption(id: string) {
  try {
    localStorage.setItem('local-captioning-id', id);
  } catch {
    /* Storage is optional. */
  }
}
function acceptCaption(value: CaptioningResult) {
  const restoring = !captionResult.value;
  if (restoring) {
    datasetPath.value = value.datasetPath;
    model.value.name = value.modelInfo.name;
    model.value.type = value.modelInfo.type;
    try {
      const draft = JSON.parse(
        localStorage.getItem('local-captioning-draft') || 'null',
      );
      if (draft?.captioningId === value.captioningId) model.value = draft.model;
    } catch {
      /* Storage is optional. */
    }
  }
  captionResult.value = value;
  if (!['queued', 'running'].includes(value.status))
    captionStopping.value = false;
  captionId.value = value.captioningId;
  rememberCaption(value.captioningId);
  if (!datasetPath.value) datasetPath.value = value.datasetPath;
  if (!model.value.name) {
    model.value.name = value.modelInfo.name;
    model.value.type = value.modelInfo.type;
  }
}
async function pollCaptions() {
  clearTimeout(captionTimer);
  const id = captionId.value;
  const current = ++captionRevision;
  if (!id || disposed || document.hidden) return;
  try {
    const status = await fetchCaptioning(id);
    if (disposed || current !== captionRevision) return;
    acceptCaption(status);
    captionError.value = '';
  } catch (cause) {
    if (disposed || current !== captionRevision) return;
    captionError.value =
      cause instanceof Error
        ? cause.message
        : 'Could not read captioning status.';
    if (cause instanceof ApiError && cause.status === 404) {
      captionId.value = '';
      captionResult.value = undefined;
      rememberCaption('');
    }
  } finally {
    if (!disposed && current === captionRevision && captionActive.value && !document.hidden)
      captionTimer = setTimeout(pollCaptions, 1500);
  }
}
async function generateCaptions() {
  if (captionActive.value || busy.value || active.value) return;
  if (!gpu.claim('captioning')) return;
  captionBusy.value = true;
  captionStopping.value = false;
  captionError.value = '';
  captionResult.value = undefined;
  captionId.value = '';
  rememberCaption('');
  try {
    const job = await startCaptioning(
      datasetPath.value.trim(),
      {
        ...model.value,
        name: model.value.name.trim(),
        characteristics: { ...model.value.characteristics },
      },
      overwriteCaptions.value,
    );
    try {
      localStorage.setItem(
        'local-captioning-draft',
        JSON.stringify({ captioningId: job.captioningId, model: model.value }),
      );
    } catch {
      /* Storage is optional. */
    }
    acceptCaption(job);
    void pollCaptions();
  } catch (cause) {
    captionError.value =
      cause instanceof Error ? cause.message : 'Could not generate captions.';
  } finally {
    captionBusy.value = false;
    await gpu.releaseClaim();
  }
}
async function stopCaptions() {
  if (!captionActive.value || captionStopping.value) return;
  captionStopping.value = true;
  clearTimeout(captionTimer);
  ++captionRevision;
  try {
    acceptCaption(await cancelCaptioning(captionId.value));
  } catch (cause) {
    captionError.value =
      cause instanceof Error ? cause.message : 'Could not cancel captioning.';
  } finally {
    if (captionActive.value) captionTimer = setTimeout(pollCaptions, 1000);
    else captionStopping.value = false;
  }
}
onMounted(() => {
  document.addEventListener('visibilitychange', onVisibilityChange);
  void refreshTrainingModels();
  try {
    jobId.value = localStorage.getItem('local-training-id') || '';
  } catch {
    /* Storage is optional. */
  }
  if (jobId.value) void poll();
  try {
    captionId.value = localStorage.getItem('local-captioning-id') || '';
  } catch {
    /* Storage is optional. */
  }
  if (captionId.value) void pollCaptions();
});
onUnmounted(() => {
  disposed = true;
  document.removeEventListener('visibilitychange', onVisibilityChange);
  ++revision;
  clearTimeout(timer);
  ++captionRevision;
  clearTimeout(captionTimer);
});
</script>
<template>
  <form class="model-form" @submit.prevent="submit">
    <fieldset class="training-grid" :disabled="busy || active">
      <section class="card panel stack-large">
        <fieldset class="stack-large" :disabled="captionActive">
          <h2>Model Information</h2>
          <div class="field">
            <label for="name">LoRA Name / Trigger Word</label>
            <input
              id="name"
              v-model="model.name"
              placeholder="e.g. person_xyz"
              pattern="[a-zA-Z0-9][a-zA-Z0-9_\-]*"
              maxlength="64"
              required
            />
            <p class="muted">
              Use this trigger word in your captions. Letters, numbers,
              underscores and hyphens only.
            </p>
          </div>
          <div class="field">
            <label for="training-base">Base Model</label>
            <div class="model-selector">
              <select
                id="training-base"
                v-model="trainingModelId"
                :disabled="modelsLoading || !trainingModels.length"
                required
              >
                <option v-if="!trainingModels.length" value="">
                  {{
                    modelsLoading
                      ? 'Looking for models…'
                      : 'No training models available'
                  }}
                </option>
                <option
                  v-for="base in trainingModels"
                  :key="base.id"
                  :value="base.id"
                >
                  {{ base.name }}
                </option>
              </select>
              <button
                type="button"
                class="icon-button"
                aria-label="Refresh training models"
                title="Refresh training models"
                :disabled="modelsLoading"
                @click="refreshTrainingModels"
              >
                <RefreshCw :class="{ spin: modelsLoading }" />
              </button>
            </div>
            <p v-if="trainingModelId === 'flux-1-dev'" class="muted">
              FLUX.1 Dev (12B non-distilled): higher portrait fidelity; uses
              automatic 60% layer offloading on 16 GB GPUs when Low VRAM is on.
            </p>
            <p v-if="modelsError" class="error" role="alert">
              {{ modelsError }}
            </p>
          </div>
          <fieldset class="field">
            <legend>Model Type</legend>
            <div class="radio-row">
              <label v-for="type in modelTypes" :key="type" class="inline">
                <input
                  v-model="model.type"
                  type="radio"
                  name="modelType"
                  :value="type"
                  @change="model.characteristics = {}"
                />
                {{ type[0].toUpperCase() + type.slice(1) }}
              </label>
            </div>
          </fieldset>
          <details>
            <summary>Characteristics (optional)</summary>
            <div class="stack details-body">
              <p class="muted">
                These values are included in the captioning prompt together with
                your trigger word and model type.
              </p>
              <CharacteristicsForm
                v-model="model.characteristics"
                :type="model.type"
              />
            </div>
          </details>
          <div class="stack">
            <div class="spread">
              <label for="dataset-path">Local Dataset Folder</label>
              <button
                type="button"
                class="icon-button"
                aria-label="View image guidelines"
                @click="guidelines?.open()"
              >
                <CircleHelp />
              </button>
            </div>
            <input
              id="dataset-path"
              v-model="datasetPath"
              placeholder="/home/your-user/Pictures/my-dataset"
              required
            />
            <button
              type="button"
              class="button outline full"
              @click="folderPicker?.open(datasetPath.trim())"
            >
              <Folder />
              Browse Folders
            </button>
            <p class="muted">
              Select JPG, PNG or WebP images on this PC. Subfolders are
              included. Training uses matching .txt captions (photo.jpg +
              photo.txt).
            </p>
          </div>
          <div class="stack">
            <label class="inline">
              <input v-model="overwriteCaptions" type="checkbox" />
              Replace existing captions
            </label>
            <button
              type="button"
              class="button outline full"
              :disabled="
                !datasetPath.trim() ||
                !model.name.trim() ||
                captionActive ||
                gpuBusy
              "
              @click="generateCaptions"
            >
              <Loader2 v-if="captionActive" class="spin" />
              {{ captionActive ? 'Generating Captions…' : 'Generate Captions' }}
            </button>
            <p class="muted">
              Uses Qwen4 locally, one image at a time. Saves descriptions beside
              the images as .txt files. Existing captions are kept unless
              replacement is selected.
            </p>
          </div>
        </fieldset>
        <div
          v-if="captionResult"
          class="stack"
          role="status"
          aria-live="polite"
        >
          <p>
            Captioning {{ captionResult.status }}:
            {{ captionResult.processed }} / {{ captionResult.total }} images
          </p>
          <progress
            :value="captionResult.processed"
            :max="captionResult.total"
            aria-label="Captioning progress"
          />
          <p class="muted">
            {{ captionResult.generated }} saved ·
            {{ captionResult.skipped }} existing captions kept
          </p>
          <p v-if="captionActive" class="muted">
            {{ captionResult.currentFile }}
          </p>
          <p v-if="captionResult.message" class="error">
            {{ captionResult.message }}
          </p>
          <p v-if="captionResult.status === 'completed'" class="muted">
            Captions are in {{ captionResult.datasetPath }}. Review them before
            training.
          </p>
          <button
            v-if="captionActive"
            type="button"
            class="button outline"
            :disabled="captionStopping"
            @click="stopCaptions"
          >
            {{
              captionStopping
                ? 'Stopping after current request…'
                : 'Cancel Captioning'
            }}
          </button>
        </div>
        <p v-if="captionError" class="error" role="alert">{{ captionError }}</p>
      </section>
      <section class="card panel stack-large">
        <h2>Training Settings</h2>
        <fieldset :disabled="captionActive">
          <TrainingSettingsForm v-model="settings" />
        </fieldset>
        <button
          class="button primary full"
          type="submit"
          :disabled="
            !datasetPath.trim() ||
            !canTrain ||
            busy ||
            active ||
            captionActive ||
            gpuBusy
          "
        >
          <Loader2 v-if="busy" class="spin" />
          <Play v-else />
          {{
            busy
              ? 'Starting Training…'
              : active
                ? 'Training in Progress'
                : 'Start Training'
          }}
        </button>
        <p class="muted">
          Runs locally using Ostris AI Toolkit. GPU tasks run one at a time;
          models are unloaded automatically between tasks.
        </p>
      </section>
    </fieldset>
    <p v-if="gpuBusy" class="muted" role="status">{{ gpuMessage }}</p>
    <section v-if="!result && !error" class="card panel training-ready stack">
      <div class="inline">
        <h2>Training Status</h2>
        <span class="badge">
          {{ busy ? 'Starting' : active ? 'Checking' : 'Ready' }}
        </span>
      </div>
      <p class="muted">
        {{
          busy
            ? 'Preparing the local dataset and starting the training container…'
            : active
              ? 'Restoring your last training job…'
              : 'Choose a dataset folder and review your settings to start.'
        }}
      </p>
      <progress
        v-if="busy || active"
        aria-label="Starting or checking training"
      />
    </section>
    <TrainingStatus
      :result="result"
      :error="error"
      :active="active"
      :stopping="stopping"
      :publishing-step="publishingStep"
      :publish-message="publishMessage"
      :publish-error="publishError"
      @cancel="cancel"
      @publish-step="publishStep"
    />
  </form>
  <DatasetFolderPicker ref="folderPicker" @select="datasetPath = $event" />
  <ImageGuidelines ref="guidelines" />
</template>
