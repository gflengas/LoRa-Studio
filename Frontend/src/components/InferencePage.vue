<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import {
  Image,
  Play,
  Loader2,
  Download,
  RotateCcw,
  Check,
  Copy,
  RefreshCw,
  Pencil,
  Trash2,
  X,
  ChevronLeft,
  ChevronRight,
} from '@lucide/vue';
import type { ModelLibrary } from '../composables/useModels';
import type { GeneratedImage, GenerationSettings, LocalLora } from '../types';
import { generateImages, renameLora, deleteLora } from '../api';
import { useGpu } from '../composables/useGpu';
const gpu = useGpu();
const { busy: gpuBusy, message: gpuMessage } = gpu;
const { library } = defineProps<{ library: ModelLibrary }>();
const emit = defineEmits<{
  train: [];
  notice: [message: string];
}>();
const {
  catalog,
  modelId,
  loraId,
  compatibleLoras,
  loading,
  error: modelError,
} = library;
const settings = ref<GenerationSettings>({
  prompt: '',
  strength: 0.8,
  guidance: null,
  width: 1024,
  height: 1024,
  images: 1,
  steps: 8,
  seed: null,
});
const selectedModel = computed(() =>
  catalog.value.models.find((model) => model.id === modelId.value),
);
const sortedLoras = computed(() =>
  [...compatibleLoras.value].sort((a, b) => {
    const ta = a.createdAt ? Date.parse(a.createdAt) : 0;
    const tb = b.createdAt ? Date.parse(b.createdAt) : 0;
    if (tb !== ta) return tb - ta;
    return a.name.localeCompare(b.name);
  }),
);
const selectedLora = computed(() =>
  compatibleLoras.value.find((lora) => lora.id === loraId.value),
);

function formatLoraDate(iso?: string) {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

function formatLoraMeta(lora: LocalLora) {
  const parts: string[] = [];
  if (lora.steps) parts.push(`${lora.steps} steps`);
  if (lora.resolution) parts.push(`${lora.resolution}px`);
  const dateText = formatLoraDate(lora.createdAt);
  if (dateText) parts.push(dateText);
  if (!lora.steps && lora.sizeMb) parts.push(`${lora.sizeMb} MB`);
  return parts.join(' · ');
}

function formatLoraOption(lora: LocalLora) {
  const meta = formatLoraMeta(lora);
  return meta ? `${lora.name} — ${meta}` : lora.name;
}

const renaming = ref(false);
const renameValue = ref('');
const confirmingDelete = ref(false);
const managingLora = ref(false);
const loraManageError = ref('');

watch(loraId, () => {
  renaming.value = false;
  confirmingDelete.value = false;
  loraManageError.value = '';
});

function startRename() {
  if (!selectedLora.value) return;
  confirmingDelete.value = false;
  loraManageError.value = '';
  renameValue.value = selectedLora.value.name;
  renaming.value = true;
}

async function saveRename() {
  const target = selectedLora.value;
  const trimmed = renameValue.value.trim();
  if (!target || !trimmed || managingLora.value) return;
  managingLora.value = true;
  loraManageError.value = '';
  try {
    await renameLora(target.id, trimmed);
    renaming.value = false;
    await library.refresh();
    emit('notice', `Renamed LoRA to "${trimmed}"`);
  } catch (cause) {
    loraManageError.value =
      cause instanceof Error ? cause.message : 'Could not rename LoRA.';
  } finally {
    managingLora.value = false;
  }
}

async function confirmDeleteLora() {
  const target = selectedLora.value;
  if (!target || managingLora.value) return;
  managingLora.value = true;
  loraManageError.value = '';
  try {
    await deleteLora(target.id);
    confirmingDelete.value = false;
    loraId.value = '';
    await library.refresh();
    emit('notice', `Deleted LoRA "${target.name}"`);
  } catch (cause) {
    loraManageError.value =
      cause instanceof Error ? cause.message : 'Could not delete LoRA.';
  } finally {
    managingLora.value = false;
  }
}

const aspectPresets = [
  { label: '1:1', sub: '1024×1024', value: '1024x1024' },
  { label: '4:5', sub: '896×1152', value: '896x1152' },
  { label: '2:3', sub: '832×1216', value: '832x1216' },
  { label: '3:4', sub: '768×1024', value: '768x1024' },
  { label: '3:2', sub: '1216×832', value: '1216x832' },
  { label: '4:3', sub: '1024×768', value: '1024x768' },
  { label: 'Fast', sub: '512×512', value: '512x512' },
];
function addTriggerWords() {
  const missing =
    selectedLora.value?.triggerWords.filter(
      (word) =>
        !settings.value.prompt.toLowerCase().includes(word.toLowerCase()),
    ) || [];
  settings.value.prompt = [missing.join(', '), settings.value.prompt.trim()]
    .filter(Boolean)
    .join(', ');
}
let initializedModelId = '';
watch(
  selectedModel,
  (model) => {
    const nextId = model?.id ?? '';
    if (!nextId || nextId === initializedModelId) return;
    initializedModelId = nextId;
    settings.value.steps = model!.defaults.steps ?? 8;
    settings.value.guidance = model!.defaults.guidance ?? null;
  },
  { immediate: true },
);
const size = ref('1024x1024');
const busy = ref(false);
const generationStatus = ref('Generating');
const error = ref('');
const output = ref<GeneratedImage[]>([]);
const expectedCount = ref(0);
const expectedAspect = ref('1 / 1');
const lightboxDialog = ref<HTMLDialogElement | null>(null);
const activeImageIndex = ref<number | null>(null);

const slotCount = computed(() =>
  busy.value ? Math.max(expectedCount.value, output.value.length) : output.value.length,
);

const gridSlots = computed(() => {
  const byIndex = new Map<number, GeneratedImage>();
  output.value.forEach((img, i) => {
    byIndex.set(img.index ?? i, img);
  });
  return Array.from({ length: slotCount.value }, (_, slotIndex) => ({
    slotIndex,
    image: byIndex.get(slotIndex) ?? null,
  }));
});

const orderedImages = computed(() =>
  [...output.value].sort((a, b) => (a.index ?? 0) - (b.index ?? 0)),
);

const activeImage = computed(() =>
  activeImageIndex.value !== null
    ? orderedImages.value[activeImageIndex.value] ?? null
    : null,
);

const canGenerate = computed(
  () => !!modelId.value && catalog.value.inferenceAvailable && !loading.value,
);

function openLightbox(image: GeneratedImage) {
  const idx = orderedImages.value.findIndex(
    (item) => item.url === image.url && item.seed === image.seed,
  );
  if (idx < 0) return;
  activeImageIndex.value = idx;
  if (lightboxDialog.value && !lightboxDialog.value.open) {
    lightboxDialog.value.showModal();
  }
}

function closeLightbox() {
  if (lightboxDialog.value?.open) {
    lightboxDialog.value.close();
  }
  activeImageIndex.value = null;
}

function stepLightbox(delta: number) {
  const total = orderedImages.value.length;
  if (activeImageIndex.value === null || total <= 1) return;
  activeImageIndex.value = (activeImageIndex.value + delta + total) % total;
}

function onLightboxBackdropClick(event: MouseEvent) {
  if (event.target === lightboxDialog.value) {
    closeLightbox();
  }
}

function onLightboxKeydown(event: KeyboardEvent) {
  if (!lightboxDialog.value?.open) return;
  if (event.key === 'ArrowLeft') {
    event.preventDefault();
    stepLightbox(-1);
  } else if (event.key === 'ArrowRight') {
    event.preventDefault();
    stepLightbox(1);
  }
}

async function copySeed(seed: number) {
  try {
    await navigator.clipboard.writeText(String(seed));
    emit('notice', `Copied seed ${seed}`);
  } catch {
    settings.value.seed = seed;
    emit('notice', 'Seed copied to generation settings');
  }
}

function reuseSeed(seed: number) {
  settings.value.seed = seed;
  emit('notice', `Seed ${seed} copied to generation settings`);
}

onMounted(() => {
  window.addEventListener('keydown', onLightboxKeydown);
});

onBeforeUnmount(() => {
  window.removeEventListener('keydown', onLightboxKeydown);
});

function imageUrl(value: string) {
  const url = new URL(value, window.location.origin);
  if (!['http:', 'https:'].includes(url.protocol))
    throw new Error('Invalid image URL returned by the backend.');
  return url.href;
}

function normalizeImages(images: GeneratedImage[]) {
  return images.map((image, i) => ({
    ...image,
    index: image.index ?? i,
    url: imageUrl(image.url),
  }));
}

async function generate() {
  if (busy.value || loading.value) return;
  if (!settings.value.prompt.trim()) return;
  if (!gpu.claim('inference')) return;
  busy.value = true;
  error.value = '';
  closeLightbox();
  try {
    const requestedModel = modelId.value;
    const requestedLora = loraId.value;
    // Check the engine on Generate, including when discovery previously failed.
    const discoveryError = await library.refresh();
    if (discoveryError) throw discoveryError;
    if (
      (requestedModel && requestedModel !== modelId.value) ||
      (requestedLora && requestedLora !== loraId.value)
    )
      throw new Error(
        'The selected model or LoRA is no longer available. Select an available one and retry.',
      );
    if (!canGenerate.value)
      throw new Error(
        'No supported model is available. Refresh the model list.',
      );
    const [width, height] = size.value.split('x').map(Number);
    const supportsGuidance = selectedModel.value?.defaults.guidance !== undefined;
    const { guidance, ...baseSettings } = settings.value;
    const request: GenerationSettings = {
      ...baseSettings,
      ...(supportsGuidance && guidance !== null && guidance !== undefined
        ? { guidance }
        : {}),
      width,
      height,
      seed:
        settings.value.seed === null || String(settings.value.seed) === ''
          ? null
          : Number(settings.value.seed),
    };
    expectedCount.value = request.images;
    expectedAspect.value = `${width} / ${height}`;
    output.value = [];
    const result = await generateImages(
      modelId.value,
      loraId.value,
      request,
      (status) => {
        generationStatus.value = status;
      },
      (partialImages, _completed, total) => {
        expectedCount.value = total;
        output.value = normalizeImages(partialImages);
      },
    );
    if (!result.images?.length)
      throw new Error('The backend returned no images.');
    output.value = normalizeImages(result.images);
  } catch (cause) {
    library.reportConnectionError(cause);
    error.value = library.connectionError.value
      ? ''
      : cause instanceof Error
        ? cause.message
        : 'Generation failed. Please retry.';
  } finally {
    busy.value = false;
    await gpu.releaseClaim();
  }
}
</script>
<template>
  <div class="inference-grid">
    <form class="card panel stack-large" @submit.prevent="generate">
      <h2>Generation</h2>
      <fieldset class="stack-large" :disabled="busy">
        <div class="field">
          <label for="inference-model">Base model</label>
          <div class="model-selector">
            <select
              id="inference-model"
              v-model="modelId"
              :disabled="loading || !catalog.models.length"
            >
              <option v-if="!catalog.models.length" value="">
                No models available
              </option>
              <option
                v-for="model in catalog.models"
                :key="model.id"
                :value="model.id"
              >
                {{ model.name }}
              </option>
            </select>
            <button
              type="button"
              class="icon-button"
              aria-label="Refresh models"
              title="Refresh models"
              :disabled="loading"
              @click="library.refresh"
            >
              <RefreshCw :class="{ spin: loading }" />
            </button>
          </div>
        </div>
        <div class="field">
          <label for="inference-lora">LoRA</label>
          <div class="model-selector">
            <select id="inference-lora" v-model="loraId" :disabled="loading">
              <option value="">None</option>
              <option
                v-for="lora in sortedLoras"
                :key="lora.id"
                :value="lora.id"
              >
                {{ formatLoraOption(lora) }}
              </option>
            </select>
            <button
              type="button"
              class="icon-button"
              aria-label="Refresh LoRAs"
              title="Refresh LoRAs"
              :disabled="loading"
              @click="library.refresh"
            >
              <RefreshCw :class="{ spin: loading }" />
            </button>
          </div>
          <div v-if="selectedLora" class="lora-meta-bar stack">
            <div class="spread">
              <span class="muted lora-meta-text">
                {{ formatLoraMeta(selectedLora) || selectedLora.id }}
                <template v-if="selectedLora.sizeMb && selectedLora.steps">
                  · {{ selectedLora.sizeMb }} MB
                </template>
              </span>
              <div class="inline">
                <button
                  type="button"
                  class="icon-button compact-icon-btn"
                  aria-label="Rename LoRA"
                  title="Rename LoRA"
                  :disabled="busy || managingLora"
                  @click="startRename"
                >
                  <Pencil :size="14" />
                </button>
                <button
                  type="button"
                  class="icon-button compact-icon-btn"
                  aria-label="Delete LoRA"
                  title="Delete LoRA"
                  :disabled="busy || managingLora"
                  @click="
                    renaming = false;
                    confirmingDelete = !confirmingDelete;
                  "
                >
                  <Trash2 :size="14" />
                </button>
              </div>
            </div>
            <div v-if="renaming" class="lora-inline-action">
              <input
                v-model="renameValue"
                type="text"
                maxlength="120"
                placeholder="New LoRA name"
                :disabled="managingLora"
                @keydown.enter.prevent="saveRename"
                @keydown.escape.prevent="renaming = false"
              />
              <button
                type="button"
                class="button primary compact-btn"
                :disabled="managingLora || !renameValue.trim()"
                @click="saveRename"
              >
                Save
              </button>
              <button
                type="button"
                class="icon-button compact-icon-btn"
                aria-label="Cancel rename"
                :disabled="managingLora"
                @click="renaming = false"
              >
                <X :size="14" />
              </button>
            </div>
            <div v-else-if="confirmingDelete" class="lora-inline-action">
              <span class="muted">Delete "{{ selectedLora.name }}"?</span>
              <button
                type="button"
                class="button outline danger-btn compact-btn"
                :disabled="managingLora"
                @click="confirmDeleteLora"
              >
                {{ managingLora ? 'Deleting…' : 'Delete' }}
              </button>
              <button
                type="button"
                class="button outline compact-btn"
                :disabled="managingLora"
                @click="confirmingDelete = false"
              >
                Cancel
              </button>
            </div>
            <p v-if="loraManageError" class="error" role="alert">
              {{ loraManageError }}
            </p>
          </div>
          <button
            v-if="selectedLora?.triggerWords.length"
            type="button"
            class="trigger-button"
            @click="addTriggerWords"
          >
            Add trigger words: {{ selectedLora.triggerWords.join(', ') }}
          </button>
        </div>
        <div class="strength">
          <label for="strength">LoRA strength</label>
          <input
            id="strength"
            v-model.number="settings.strength"
            type="range"
            min="0"
            max="2"
            step="0.05"
            :disabled="!loraId"
          />
          <output for="strength">{{ settings.strength.toFixed(2) }}</output>
        </div>
        <div
          v-if="selectedModel?.defaults.guidance !== undefined"
          class="field"
        >
          <div class="strength">
            <label for="guidance">Model guidance</label>
            <input
              id="guidance"
              v-model.number="settings.guidance"
              type="range"
              min="1"
              max="5"
              step="0.1"
            />
            <output for="guidance">
              {{
                (
                  settings.guidance ?? selectedModel.defaults.guidance
                ).toFixed(1)
              }}
            </output>
          </div>
          <p class="muted lora-meta-text">
            Lower (2.0–2.5) gives a raw, natural photo look; default (3.5) is
            more polished.
          </p>
        </div>
        <div class="field">
          <label for="prompt">Prompt</label>
          <textarea
            id="prompt"
            v-model="settings.prompt"
            rows="4"
            placeholder="Describe the portrait you want to create…"
            required
          />
        </div>
        <div class="field">
          <label>Aspect Ratio &amp; Size</label>
          <div class="aspect-presets" role="group" aria-label="Aspect ratio presets">
            <button
              v-for="preset in aspectPresets"
              :key="preset.value"
              type="button"
              class="aspect-preset"
              :aria-pressed="size === preset.value"
              @click="size = preset.value"
            >
              <strong>{{ preset.label }}</strong>
              <span>{{ preset.sub }}</span>
            </button>
          </div>
        </div>
        <div class="field-grid inference-numeric-grid">
          <div class="field">
            <label for="image-count">Images</label>
            <input
              id="image-count"
              v-model.number="settings.images"
              type="number"
              min="1"
              max="4"
              required
            />
          </div>
          <div class="field">
            <label for="inference-steps">Steps</label>
            <input
              id="inference-steps"
              :disabled="selectedModel?.fixedSteps"
              v-model.number="settings.steps"
              type="number"
              min="1"
              max="150"
              required
            />
          </div>
          <div class="field">
            <label for="seed">Seed</label>
            <input
              id="seed"
              v-model.number="settings.seed"
              type="number"
              min="0"
              max="4294967295"
              placeholder="Random"
            />
          </div>
        </div>
        <button
          class="button primary full"
          :disabled="loading || busy || gpuBusy || !settings.prompt.trim()"
        >
          <Loader2 v-if="busy" class="spin" />
          <Play v-else />
          {{ busy ? `${generationStatus}…` : 'Generate Image' }}
        </button>
      </fieldset>
      <p v-if="gpuBusy" class="muted" role="status">{{ gpuMessage }}</p>
      <p v-if="modelError" class="notice" role="status">{{ modelError }}</p>
      <p v-else-if="!canGenerate" class="notice" role="status">
        {{
          loading
            ? 'Looking for models…'
            : 'No supported models found. Add the model files and refresh above.'
        }}
      </p>
      <p v-else class="muted centered">Runs on this PC</p>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
    </form>
    <section
      class="card panel output-panel stack"
      :aria-busy="busy"
      aria-label="Generated output"
    >
      <div class="spread">
        <h2>Output</h2>
        <span v-if="busy" class="badge inline">
          <Loader2 :size="14" class="spin" />
          {{ generationStatus }}
        </span>
        <span v-else-if="orderedImages.length" class="badge inline">
          <Check :size="14" />
          Completed
        </span>
      </div>
      <div v-if="!slotCount" class="output-empty">
        <Loader2 v-if="busy" class="spin" />
        <Image v-else />
        <h3>
          {{
            busy ? 'Creating your images…' : 'Your next portrait starts here'
          }}
        </h3>
        <p class="muted">
          {{
            busy
              ? 'Each image will appear here as soon as it finishes.'
              : 'Choose a model, add a prompt, and generate an image.'
          }}
        </p>
      </div>
      <template v-else>
        <div
          class="output-grid"
          :class="{ single: slotCount === 1 }"
        >
          <template v-for="slot in gridSlots" :key="slot.slotIndex">
            <button
              v-if="slot.image"
              type="button"
              class="output-card"
              :aria-label="`Inspect generated image ${slot.slotIndex + 1}, seed ${slot.image.seed}`"
              @click="openLightbox(slot.image)"
            >
              <div
                class="output-card-media"
                :style="{
                  aspectRatio: `${slot.image.width} / ${slot.image.height}`,
                }"
              >
                <img
                  :src="slot.image.url"
                  :alt="`Generated portrait ${slot.slotIndex + 1}`"
                />
              </div>
              <div class="output-card-meta">
                <span>#{{ slot.slotIndex + 1 }}</span>
                <span class="muted">Seed {{ slot.image.seed }}</span>
              </div>
            </button>
            <div
              v-else
              class="output-card output-card-placeholder"
              aria-live="polite"
            >
              <div
                class="output-card-media output-placeholder-box"
                :style="{ aspectRatio: expectedAspect }"
              >
                <Loader2 class="spin" :size="24" />
                <span class="muted">
                  {{
                    slot.slotIndex === orderedImages.length
                      ? `Generating #${slot.slotIndex + 1}…`
                      : `Waiting for #${slot.slotIndex + 1}…`
                  }}
                </span>
              </div>
              <div class="output-card-meta">
                <span>#{{ slot.slotIndex + 1 }}</span>
                <span class="muted">Pending</span>
              </div>
            </div>
          </template>
        </div>
      </template>
    </section>

    <dialog
      ref="lightboxDialog"
      class="output-lightbox"
      aria-label="Generated image preview"
      @click="onLightboxBackdropClick"
      @close="activeImageIndex = null"
    >
      <div v-if="activeImage && activeImageIndex !== null" class="stack">
        <div class="spread">
          <div class="stack" style="gap: 2px">
            <strong>
              Image {{ activeImageIndex + 1 }} of {{ orderedImages.length }}
            </strong>
            <span class="muted lora-meta-text">
              {{ activeImage.width }} × {{ activeImage.height }} · Seed
              {{ activeImage.seed }}
            </span>
          </div>
          <button
            type="button"
            class="button outline icon-button"
            aria-label="Close preview"
            @click="closeLightbox"
          >
            <X :size="16" />
          </button>
        </div>
        <img
          class="output-lightbox-img"
          :src="activeImage.url"
          :alt="`Generated portrait ${activeImageIndex + 1}`"
        />
        <div class="output-actions">
          <a
            class="button primary"
            :href="activeImage.url"
            :download="`lora-${activeImage.seed}.png`"
          >
            <Download :size="16" />
            Save Image
          </a>
          <button
            type="button"
            class="button outline"
            @click="reuseSeed(activeImage.seed)"
          >
            <RotateCcw :size="16" />
            Reuse Seed
          </button>
          <button
            type="button"
            class="button outline"
            @click="copySeed(activeImage.seed)"
          >
            <Copy :size="16" />
            Copy Seed
          </button>
        </div>
        <div v-if="orderedImages.length > 1" class="spread">
          <button
            type="button"
            class="button outline"
            @click="stepLightbox(-1)"
          >
            <ChevronLeft :size="16" />
            Previous
          </button>
          <button
            type="button"
            class="button outline"
            @click="stepLightbox(1)"
          >
            Next
            <ChevronRight :size="16" />
          </button>
        </div>
      </div>
    </dialog>
  </div>
</template>
