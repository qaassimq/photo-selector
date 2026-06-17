<template>
  <div>
    <div class="d-flex align-center flex-wrap mb-4 ga-2">
      <h1 class="text-h4">Results</h1>
      <v-chip v-if="data" color="primary" variant="tonal" prepend-icon="mdi-star">
        {{ data.counts.shortlisted }} shortlisted
      </v-chip>
      <v-chip v-if="data" variant="outlined">{{ data.counts.total }} scored</v-chip>
      <v-chip v-if="data && data.counts.gated" color="warning" variant="tonal">
        {{ data.counts.gated }} gated
      </v-chip>
      <v-spacer />
      <v-btn color="primary" variant="tonal" prepend-icon="mdi-sync" :loading="reranking" @click="rerank">
        Re-rank
      </v-btn>
      <v-btn variant="text" prepend-icon="mdi-folder-refresh" @click="rescan">Rescan folder</v-btn>
      <v-btn variant="text" prepend-icon="mdi-file-delimited" :href="csvUrl">CSV</v-btn>
      <v-btn variant="text" prepend-icon="mdi-code-json" :href="jsonUrl">JSON</v-btn>
    </div>

    <v-card border flat class="pa-3 mb-4">
      <div class="d-flex align-center flex-wrap ga-4">
        <v-select
          v-model="sortKey"
          :items="sortItems"
          label="Sort by"
          density="compact"
          hide-details
          style="max-width: 260px"
        />
        <v-switch v-model="shortlistOnly" color="primary" label="Shortlist only" hide-details inset />
        <v-switch v-model="hideGated" color="primary" label="Hide gated" hide-details inset />
        <v-spacer />
        <span class="text-caption text-medium-emphasis">{{ visible.length }} shown</span>
      </div>
    </v-card>

    <v-alert v-if="store.error" type="error" variant="tonal" :text="store.error" class="mb-4" />
    <v-progress-linear v-if="store.loading" indeterminate color="primary" class="mb-4" />

    <v-row>
      <v-col v-for="im in visible" :key="im.image_id" cols="12" sm="6" md="4" lg="3">
        <v-card border flat :class="{ 'opacity-60': im.gated }">
          <div class="position-relative">
            <v-img :src="im.thumb_url" :alt="im.filename" aspect-ratio="1.5" cover>
              <template #error>
                <div class="d-flex align-center justify-center fill-height bg-surface-variant">
                  <v-icon icon="mdi-image-off" />
                </div>
              </template>
            </v-img>
            <v-chip
              class="position-absolute"
              style="top: 8px; left: 8px"
              :color="scoreColor(im.overall)"
              size="small"
              label
            >
              <v-icon start icon="mdi-star" />{{ im.overall }}
            </v-chip>
            <v-chip
              v-if="im.rank"
              class="position-absolute"
              style="top: 8px; right: 8px"
              color="surface"
              size="small"
              label
            >
              #{{ im.rank }}
            </v-chip>
            <v-chip
              v-if="im.gated"
              class="position-absolute"
              style="bottom: 8px; left: 8px"
              color="warning"
              size="x-small"
              label
            >
              gated
            </v-chip>
          </div>

          <v-card-text class="py-2">
            <div class="text-body-2 text-truncate" :title="im.filename">{{ im.filename }}</div>
          </v-card-text>

          <v-expansion-panels variant="accordion" flat>
            <v-expansion-panel>
              <v-expansion-panel-title class="text-caption">Score breakdown</v-expansion-panel-title>
              <v-expansion-panel-text>
                <div v-for="cell in im.criteria" :key="cell.criterion_id" class="mb-3">
                  <div class="d-flex align-center text-caption mb-1">
                    <span>{{ cell.name }}</span>
                    <v-icon
                      v-if="cell.triggered"
                      size="14"
                      class="ml-1"
                      :color="cell.threshold_mode === 'gate' ? 'warning' : 'orange'"
                      icon="mdi-alert"
                    />
                    <v-spacer />
                    <span class="font-weight-medium">{{ cell.effective_sub }}</span>
                    <span class="text-medium-emphasis ml-1">/100 · w{{ Math.round(cell.weight_norm * 100) }}</span>
                  </div>
                  <v-progress-linear
                    :model-value="cell.effective_sub"
                    :color="cell.type === 'semantic' ? 'tertiary' : 'primary'"
                    height="6"
                    rounded
                  />
                </div>
              </v-expansion-panel-text>
            </v-expansion-panel>
          </v-expansion-panels>
        </v-card>
      </v-col>
    </v-row>

    <v-empty-state
      v-if="!store.loading && visible.length === 0"
      icon="mdi-image-search"
      title="No images to show"
      text="Adjust the filters, or check that the run produced results."
    />

    <v-snackbar v-model="snackbar" :timeout="2500" color="primary">{{ snackbarText }}</v-snackbar>
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api/client'
import { useResultsStore } from '../stores/results'

const props = defineProps({ runId: String })
const store = useResultsStore()
const router = useRouter()

const sortKey = ref('overall')
const shortlistOnly = ref(false)
const hideGated = ref(true)
const reranking = ref(false)
const snackbar = ref(false)
const snackbarText = ref('')

const data = computed(() => store.data)
const csvUrl = computed(() => api.exportRunUrl(props.runId, 'csv', shortlistOnly.value))
const jsonUrl = computed(() => api.exportRunUrl(props.runId, 'json', shortlistOnly.value))

const sortItems = computed(() => {
  const base = [{ title: 'Overall score', value: 'overall' }]
  const crits = data.value?.criteria?.criteria || []
  for (const c of crits) {
    if (c.enabled) base.push({ title: c.name, value: `crit:${c.id}` })
  }
  return base
})

const visible = computed(() => {
  let imgs = (data.value?.images || []).slice()
  if (shortlistOnly.value) imgs = imgs.filter((i) => i.shortlisted)
  if (hideGated.value) imgs = imgs.filter((i) => !i.gated)
  if (sortKey.value === 'overall') {
    imgs.sort((a, b) => b.overall - a.overall)
  } else {
    const cid = sortKey.value.slice(5)
    const val = (im) => {
      const cell = im.criteria.find((c) => c.criterion_id === cid)
      return cell ? cell.effective_sub : -1
    }
    imgs.sort((a, b) => val(b) - val(a))
  }
  return imgs
})

function scoreColor(v) {
  if (v >= 70) return 'success'
  if (v >= 45) return 'primary'
  if (v >= 25) return 'warning'
  return 'error'
}

async function rerank() {
  // Instant re-rank: re-applies the current active criteria over cached
  // metrics/embeddings (no folder rescan). Reflects saved criteria edits.
  reranking.value = true
  try {
    await store.rescore()
    snackbarText.value = 'Re-ranked with current criteria'
  } catch (e) {
    snackbarText.value = e?.response?.data?.detail || 'Re-rank failed'
  } finally {
    reranking.value = false
    snackbar.value = true
  }
}

async function rescan() {
  // Full re-run on the same folder (picks up added/removed files), current criteria.
  const folder = data.value?.folder_path
  if (!folder) return
  try {
    const { run_id } = await api.startRun(folder)
    localStorage.setItem('lastRunId', run_id)
    router.push(`/progress/${run_id}`)
  } catch (e) {
    snackbarText.value = e?.response?.data?.detail || 'Rescan failed'
    snackbar.value = true
  }
}

onMounted(() => store.fetchResults(props.runId))
watch(() => props.runId, (id) => store.fetchResults(id))
</script>
