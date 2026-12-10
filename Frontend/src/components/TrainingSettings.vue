<script setup lang="ts">
import { computed, ref } from 'vue';
import { ChevronDown, ChevronUp } from '@lucide/vue';
import type { TrainingSettings } from '../types';
const settings = defineModel<TrainingSettings>({ required: true });
const advanced = ref(true);
const optimizers = { adamw8bit: 'AdamW 8-bit', adamw: 'AdamW' };
const schedulers = { constant: 'Constant', cosine: 'Cosine', linear: 'Linear' };
const loraAlphaInput = computed({
  get: () =>
    settings.value.loraAlpha === null ? '' : String(settings.value.loraAlpha),
  set: (value: string) => {
    const trimmed = value.trim();
    if (!trimmed) {
      settings.value.loraAlpha = null;
      return;
    }
    const parsed = Number(trimmed);
    if (Number.isInteger(parsed) && parsed >= 1 && parsed <= 128) {
      settings.value.loraAlpha = parsed;
    }
  },
});
const offloadPercent = computed({
  get: () => Math.round(settings.value.transformerOffloadPercent * 100),
  set: (value: number | string) => {
    const parsed = typeof value === 'number' ? value : Number(value);
    if (!Number.isFinite(parsed)) return;
    settings.value.transformerOffloadPercent =
      Math.min(100, Math.max(0, Math.round(parsed))) / 100;
  },
});
const sampleEveryInput = computed({
  get: () =>
    settings.value.sampleEvery === null ? '' : String(settings.value.sampleEvery),
  set: (value: string) => {
    const trimmed = value.trim();
    if (!trimmed) {
      settings.value.sampleEvery = null;
      return;
    }
    const parsed = Number(trimmed);
    if (Number.isInteger(parsed) && parsed >= 0 && parsed <= 10000) {
      settings.value.sampleEvery = parsed;
    }
  },
});
</script>
<template>
  <div class="stack">
    <div class="field">
      <label for="steps">Steps</label>
      <input
        id="steps"
        v-model.number="settings.steps"
        max="10000"
        type="number"
        min="1"
        required
      />
    </div>
    <button
      type="button"
      class="button outline full"
      :aria-expanded="advanced"
      aria-controls="advanced-settings"
      @click="advanced = !advanced"
    >
      <ChevronUp v-if="advanced" />
      <ChevronDown v-else />
      {{ advanced ? 'Hide' : 'Show' }}
      Advanced Options
    </button>
    <div v-show="advanced" id="advanced-settings" class="field-grid">
      <div class="field">
        <label for="loraRank">LoRA Rank</label>
        <input
          id="loraRank"
          v-model.number="settings.loraRank"
          type="number"
          min="4"
          max="128"
          required
        />
      </div>
      <div class="field">
        <label for="loraAlpha">LoRA Alpha</label>
        <input
          id="loraAlpha"
          v-model="loraAlphaInput"
          type="number"
          min="1"
          max="128"
          placeholder="Same as LoRA Rank"
        />
        <p class="muted">
          Leave blank to match Rank; lower alpha (e.g. Rank / 2) softens
          adaptation.
        </p>
      </div>
      <div class="field">
        <label for="learningRate">Learning Rate</label>
        <input
          id="learningRate"
          v-model.number="settings.learningRate"
          type="number"
          step="any"
          min="0.00000001"
          max="0.001"
          required
        />
      </div>
      <div class="field">
        <label for="lrScheduler">LR Scheduler</label>
        <select id="lrScheduler" v-model="settings.lrScheduler">
          <option
            v-for="(label, value) in schedulers"
            :key="value"
            :value="value"
          >
            {{ label }}
          </option>
        </select>
      </div>
      <div class="field">
        <label for="batchSize">Batch Size</label>
        <input
          id="batchSize"
          max="4"
          v-model.number="settings.batchSize"
          type="number"
          min="1"
          required
        />
      </div>
      <div class="field">
        <label for="gradientAccumulation">Gradient Accumulation</label>
        <input
          id="gradientAccumulation"
          v-model.number="settings.gradientAccumulation"
          type="number"
          min="1"
          max="8"
          required
        />
      </div>
      <div class="field">
        <label for="resolution">Resolution</label>
        <input
          id="resolution"
          v-model="settings.resolution"
          placeholder="512,768,1024"
          required
        />
        <p class="muted">
          Comma-separated list of resolutions (e.g., 512,768,1024)
        </p>
      </div>
      <div class="field">
        <label for="captionDropoutRate">Caption Dropout Rate</label>
        <input
          id="captionDropoutRate"
          v-model.number="settings.captionDropoutRate"
          type="number"
          step="0.01"
          min="0"
          max="0.5"
          required
        />
      </div>
      <div class="field">
        <label for="optimizer">Optimizer</label>
        <select id="optimizer" v-model="settings.optimizer">
          <option
            v-for="(label, value) in optimizers"
            :key="value"
            :value="value"
          >
            {{ label }}
          </option>
        </select>
      </div>
      <div class="field">
        <label for="offloadPercent">Transformer Offload (%)</label>
        <input
          id="offloadPercent"
          v-model.number="offloadPercent"
          type="number"
          min="0"
          max="100"
          step="5"
          required
        />
        <p class="muted">
          0% keeps all layers on GPU (fastest); raise if VRAM runs tight.
        </p>
      </div>
      <div class="field">
        <label for="sampleEvery">Sample Every (steps)</label>
        <input
          id="sampleEvery"
          v-model="sampleEveryInput"
          type="number"
          min="0"
          max="10000"
          placeholder="Same as Save Every"
        />
        <p class="muted">
          Leave blank to match Save Every; 0 disables preview sampling.
        </p>
      </div>
      <div class="stack full-row">
        <label class="inline">
          <input v-model="settings.useEma" type="checkbox" />
          Use EMA smoothing (decay 0.99; best for longer 2,000+ step runs)
        </label>
        <label class="inline">
          <input v-model="settings.diffOutputPreservation" type="checkbox" />
          Differential Output Preservation (preserves base realism; ~2× slower
          and disables cached text embeddings)
        </label>
        <label class="inline">
          <input v-model="settings.compileModel" type="checkbox" />
          Compile transformer blocks with torch.compile (~1.65× faster; cached
          after first run)
        </label>
        <label class="inline">
          <input
            v-model="settings.cacheTextEmbeddings"
            type="checkbox"
            :disabled="settings.diffOutputPreservation"
          />
          Cache text embeddings and unload text encoder
        </label>
        <label class="inline">
          <input v-model="settings.gradientCheckpointing" type="checkbox" />
          Gradient checkpointing (required on 16 GB GPUs; only disable on 24
          GB+)
        </label>
        <label class="inline">
          <input v-model="settings.lowVram" type="checkbox" />
          Low VRAM loading (recommended on 16 GB GPUs)
        </label>
        <label class="inline">
          <input v-model="settings.skipFirstSample" type="checkbox" />
          Skip initial step-0 preview sample
        </label>
      </div>
    </div>
    <div class="field-grid">
      <div class="field">
        <label for="saveEvery">Save Every (steps)</label>
        <input
          id="saveEvery"
          v-model.number="settings.saveEvery"
          type="number"
          min="1"
          max="1000"
          required
        />
      </div>
      <div class="field">
        <label for="trainingSeed">Seed</label>
        <input
          id="trainingSeed"
          v-model.number="settings.seed"
          type="number"
          min="0"
          max="4294967295"
          required
        />
      </div>
    </div>
  </div>
</template>
