<script setup lang="ts">
import { computed, ref, watch } from 'vue';
import {
  Image,
  Play,
  Loader2,
  Download,
  RotateCcw,
  Check,
  RefreshCw,
  GraduationCap,
} from '@lucide/vue';
import type { ModelLibrary } from '../composables/useModels';
import type { GeneratedImage, GenerationSettings } from '../types';
import { generateImages } from '../api';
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
  width: 1024,
  height: 1024,
  images: 1,
  steps: 8,
  seed: null,
});
const selectedModel = computed(() =>
  catalog.value.models.find((model) => model.id === modelId.value),
);
const selectedLora = computed(() =>
  compatibleLoras.value.find((lora) => lora.id === loraId.value),
);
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
watch(
  modelId,
  () => {
    const model = selectedModel.value;
    settings.value.steps = model?.defaults.steps ?? 8;
  },
  { immediate: true },
);
const size = ref('1024x1024');
const busy = ref(false);
const generationStatus = ref('Generating');
const error = ref('');
const output = ref<GeneratedImage[]>([]);
const index = ref(0);
const current = computed(() => output.value[index.value]);
const canGenerate = computed(
  () => !!modelId.value && catalog.value.inferenceAvailable && !loading.value,
);
function imageUrl(value: string) {
  const url = new URL(value, window.location.origin);
  if (!['http:', 'https:'].includes(url.protocol))
    throw new Error('Invalid image URL returned by the backend.');
  return url.href;
}
async function generate() {
  if (busy.value || loading.value) return;
  if (!settings.value.prompt.trim()) return;
  if (!gpu.claim('inference')) return;
  busy.value = true;
  error.value = '';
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
    const request = {
      ...settings.value,
      width,
      height,
      seed:
        settings.value.seed === null || String(settings.value.seed) === ''
          ? null
          : Number(settings.value.seed),
    };
    const result = await generateImages(
      modelId.value,
      loraId.value,
      request,
      (status) => {
        generationStatus.value = status;
      },
    );
    if (!result.images?.length)
      throw new Error('The backend returned no images.');
    output.value = result.images.map((image) => ({
      ...image,
      url: imageUrl(image.url),
    }));
    index.value = 0;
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
                v-for="lora in compatibleLoras"
                :key="lora.id"
                :value="lora.id"
              >
                {{ lora.name }}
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
        <div class="field-grid">
          <div class="field">
            <label for="image-size">Size</label>
            <select id="image-size" v-model="size">
              <option value="1024x1024">1024 × 1024</option>
              <option value="768x1024">768 × 1024</option>
              <option value="1024x768">1024 × 768</option>
              <option value="512x512">512 × 512</option>
            </select>
          </div>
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
        <span v-if="busy" class="badge">{{ generationStatus }}</span>
        <span v-else-if="current" class="badge inline">
          <Check />
          Completed
        </span>
      </div>
      <div v-if="!current" class="output-empty">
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
              ? 'The result will appear here when it is ready.'
              : 'Choose a model, add a prompt, and generate an image.'
          }}
        </p>
      </div>
      <template v-else>
        <img
          class="generated-image"
          :src="current.url"
          :alt="`Generated portrait ${index + 1}`"
        />
        <div v-if="output.length > 1" class="output-thumbnails">
          <button
            v-for="(image, i) in output"
            :key="i"
            type="button"
            :aria-label="`View image ${i + 1}`"
            :aria-pressed="index === i"
            @click="index = i"
          >
            <img :src="image.url" alt="" />
          </button>
        </div>
        <div class="output-actions">
          <a
            class="button outline"
            :href="current.url"
            :download="`lora-${current.seed}.png`"
          >
            <Download />
            Save Image
          </a>
          <button
            class="button outline"
            @click="
              settings.seed = current!.seed;
              emit('notice', 'Seed copied to generation settings');
            "
          >
            <RotateCcw />
            Reuse Seed
          </button>
          <button class="button outline" @click="emit('train')">
            <GraduationCap />
            Open Training
          </button>
        </div>
        <p class="muted">
          {{ current.width }} × {{ current.height }} · Seed {{ current.seed }}
        </p>
      </template>
    </section>
  </div>
</template>
