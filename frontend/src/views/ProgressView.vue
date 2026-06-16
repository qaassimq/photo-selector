<template>
  <div class="d-flex flex-column align-center justify-center" style="min-height: 60vh">
    <v-card border flat class="pa-8 text-center" max-width="560" width="100%">
      <v-icon size="48" color="primary" :icon="icon" class="mb-3" />
      <h2 class="text-h5 mb-1">{{ title }}</h2>
      <p class="text-body-2 text-medium-emphasis mb-5">{{ progress?.message || 'Working…' }}</p>

      <v-progress-linear
        :model-value="progress?.pct || 0"
        :indeterminate="phaseIndeterminate"
        color="primary"
        height="10"
        rounded
        class="mb-2"
      />
      <div class="text-caption text-medium-emphasis mb-5">
        {{ progress?.processed || 0 }} / {{ progress?.total || 0 }} images
        <span v-if="progress?.pct"> · {{ progress.pct }}%</span>
      </div>

      <div class="d-flex justify-center ga-3">
        <v-btn
          v-if="!done"
          variant="text"
          color="error"
          prepend-icon="mdi-close"
          @click="goHome"
        >
          Back
        </v-btn>
        <v-btn v-if="done && !error" color="primary" prepend-icon="mdi-format-list-numbered" @click="goResults">
          View results
        </v-btn>
      </div>

      <v-alert v-if="error" type="error" variant="tonal" class="mt-4" :text="progress?.message || 'Run failed'" />
    </v-card>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api/client'

const props = defineProps({ runId: String })
const router = useRouter()
const progress = ref(null)
let es = null

const done = computed(() => progress.value?.done)
const error = computed(() => progress.value?.status === 'error')
const phaseIndeterminate = computed(
  () => progress.value && ['pending', 'scanning'].includes(progress.value.status) && !progress.value.total
)
const icon = computed(() =>
  error.value ? 'mdi-alert-circle' : done.value ? 'mdi-check-circle' : 'mdi-cog'
)
const title = computed(() => {
  const s = progress.value?.status
  if (s === 'done') return 'Culling complete'
  if (s === 'error') return 'Run failed'
  if (s === 'cancelled') return 'Run cancelled'
  if (s === 'scanning') return 'Scanning folder…'
  return 'Scoring images…'
})

function goResults() {
  router.push(`/results/${props.runId}`)
}
function goHome() {
  router.push('/')
}

onMounted(() => {
  es = api.progressSource(props.runId)
  es.addEventListener('progress', (ev) => {
    progress.value = JSON.parse(ev.data)
    if (progress.value.done) {
      es.close()
      if (progress.value.status === 'done') setTimeout(goResults, 600)
    }
  })
  es.addEventListener('error', () => {
    // fall back to a single poll if SSE drops
    api.getRun(props.runId).then((p) => (progress.value = p)).catch(() => {})
  })
})

onBeforeUnmount(() => {
  if (es) es.close()
})
</script>
