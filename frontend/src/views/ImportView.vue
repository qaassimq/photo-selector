<template>
  <div>
    <h1 class="text-h4 mb-1">Import a shoot</h1>
    <p class="text-body-1 text-medium-emphasis mb-6">
      Point the tool at one event folder of JPEG/RAW frames. Originals are never modified.
    </p>

    <v-row>
      <v-col cols="12" md="7">
        <v-card class="pa-5" border flat>
          <div class="text-overline mb-2">Source folder</div>
          <v-text-field
            v-model="folder"
            label="Folder path"
            placeholder="C:\\shoots\\2026-06-16-wedding"
            prepend-inner-icon="mdi-folder"
            @keyup.enter="scan"
          />
          <div class="d-flex ga-3">
            <v-btn variant="tonal" prepend-icon="mdi-magnify" :loading="scanning" @click="scan">
              Scan preview
            </v-btn>
            <v-btn
              color="primary"
              prepend-icon="mdi-play"
              :disabled="!preview || preview.count === 0"
              :loading="starting"
              @click="start"
            >
              Start culling
            </v-btn>
          </div>

          <v-alert v-if="error" type="error" variant="tonal" class="mt-4" :text="error" />

          <div v-if="preview" class="mt-5">
            <v-chip color="primary" variant="tonal" prepend-icon="mdi-image-multiple">
              {{ preview.count }} supported images found
            </v-chip>
            <div class="d-flex flex-wrap ga-2 mt-3">
              <v-chip v-for="name in preview.sample" :key="name" size="x-small" variant="outlined">
                {{ name }}
              </v-chip>
            </div>
          </div>
        </v-card>
      </v-col>

      <v-col cols="12" md="5">
        <v-card class="pa-5" border flat>
          <div class="d-flex align-center mb-2">
            <div class="text-overline">Active criteria</div>
            <v-spacer />
            <v-btn size="small" variant="text" append-icon="mdi-tune" to="/criteria">Manage</v-btn>
          </div>
          <v-list density="comfortable" lines="two">
            <v-list-item v-for="c in criteria" :key="c.id" :title="c.name">
              <template #prepend>
                <v-icon :icon="c.type === 'semantic' ? 'mdi-text-search' : 'mdi-camera-iris'" />
              </template>
              <v-list-item-subtitle>
                {{ c.type }} · weight {{ Math.round(c.weight * 100) }} ·
                {{ c.enabled ? 'enabled' : 'disabled' }}
              </v-list-item-subtitle>
            </v-list-item>
          </v-list>
        </v-card>
      </v-col>
    </v-row>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { api } from '../api/client'
import { useCriteriaStore } from '../stores/criteria'

const router = useRouter()
const store = useCriteriaStore()
const criteria = computed(() => store.criteria)

const folder = ref('')
const preview = ref(null)
const scanning = ref(false)
const starting = ref(false)
const error = ref(null)

async function scan() {
  error.value = null
  preview.value = null
  if (!folder.value) return
  scanning.value = true
  try {
    preview.value = await api.scanPreview(folder.value)
  } catch (e) {
    error.value = e?.response?.data?.detail || e.message
  } finally {
    scanning.value = false
  }
}

async function start() {
  error.value = null
  starting.value = true
  try {
    const { run_id } = await api.startRun(folder.value)
    localStorage.setItem('lastRunId', run_id)
    router.push(`/progress/${run_id}`)
  } catch (e) {
    error.value = e?.response?.data?.detail || e.message
  } finally {
    starting.value = false
  }
}

onMounted(() => {
  if (!store.doc) store.loadActive()
})
</script>
