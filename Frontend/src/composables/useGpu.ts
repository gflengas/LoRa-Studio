import { computed, ref } from 'vue';
import { fetchGpuStatus, type GpuStatus } from '../api';

const status = ref<GpuStatus>({
  busy: true,
  message: 'Checking GPU availability…',
});
const pending = ref<GpuStatus['operation']>();
const busy = computed(() => !!pending.value || status.value.busy);
const message = computed(() => {
  if (!busy.value) return '';
  if (status.value.message) return status.value.message;
  const operation = pending.value || status.value.operation || 'another task';
  return `GPU busy: ${operation}. Other tasks are available when it finishes.`;
});
let timer: ReturnType<typeof setTimeout> | undefined;
let polling = false;
let revision = 0;

async function refresh() {
  const current = ++revision;
  try {
    const value = await fetchGpuStatus();
    if (current === revision) status.value = value;
  } catch {
    if (current === revision)
      status.value = {
        busy: true,
        message: 'Cannot check GPU availability. Check the backend connection.',
      };
  }
}

async function poll() {
  await refresh();
  if (polling) timer = setTimeout(poll, 2000);
}

export function useGpu() {
  return {
    busy,
    message,
    refresh,
    claim(operation: NonNullable<GpuStatus['operation']>) {
      if (busy.value) return false;
      pending.value = operation;
      return true;
    },
    async releaseClaim() {
      await refresh();
      pending.value = undefined;
    },
    startPolling() {
      if (polling) return;
      polling = true;
      void poll();
    },
    stopPolling() {
      polling = false;
      clearTimeout(timer);
    },
  };
}
