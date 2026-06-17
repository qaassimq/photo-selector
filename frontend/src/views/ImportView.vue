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
          >
            <template #append-inner>
              <v-btn size="small" variant="tonal" prepend-icon="mdi-folder-search" @click="openBrowse">
                Browse
              </v-btn>
            </template>
          </v-text-field>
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

    <!-- Folder picker dialog -->
    <v-dialog v-model="browseDialog" max-width="640" scrollable>
      <v-card class="pa-2">
        <v-card-title class="d-flex align-center">
          <v-icon icon="mdi-folder-search" class="mr-2" />
          Choose a folder
          <v-spacer />
          <v-btn
            size="small"
            variant="tonal"
            prepend-icon="mdi-monitor"
            :loading="nativeLoading"
            @click="useNative"
          >
            System dialog
          </v-btn>
        </v-card-title>
        <v-card-subtitle class="text-truncate">
          {{ browseData && !browseData.is_root ? browseData.path : 'This PC' }}
        </v-card-subtitle>
        <v-card-text style="min-height: 320px">
          <v-alert v-if="browseError" type="error" variant="tonal" class="mb-2" :text="browseError" />
          <v-progress-linear v-if="browseLoading" indeterminate color="primary" class="mb-2" />
          <v-list density="comfortable" class="py-0">
            <v-list-item
              v-if="browseData && !browseData.is_root"
              prepend-icon="mdi-arrow-up-left"
              title=".."
              @click="navigate(browseData.parent)"
            />
            <v-list-item
              v-for="d in (browseData?.drives || [])"
              :key="d.path"
              prepend-icon="mdi-harddisk"
              :title="d.name"
              :subtitle="d.path"
              @click="navigate(d.path)"
            />
            <v-list-item
              v-for="e in (browseData?.entries || [])"
              :key="e.path"
              prepend-icon="mdi-folder"
              :title="e.name"
              @click="navigate(e.path)"
            />
            <v-list-item
              v-if="browseData && !browseData.is_root && browseData.entries.length === 0"
              disabled
              prepend-icon="mdi-folder-open-outline"
              title="No subfolders here"
            />
          </v-list>
        </v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="browseDialog = false">Cancel</v-btn>
          <v-btn
            color="primary"
            variant="tonal"
            :disabled="!browseData || browseData.is_root"
            @click="selectCurrent"
          >
            Select this folder
          </v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>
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

// folder picker
const browseDialog = ref(false)
const browseData = ref(null)
const browseLoading = ref(false)
const browseError = ref(null)
const nativeLoading = ref(false)

async function openBrowse() {
  browseDialog.value = true
  await navigate(folder.value || null)
}
async function navigate(path) {
  browseLoading.value = true
  browseError.value = null
  try {
    browseData.value = await api.fsList(path)
  } catch (e) {
    if (path) {
      try {
        browseData.value = await api.fsList(null) // fall back to drive list
      } catch (e2) {
        browseError.value = e2?.response?.data?.detail || e2.message
      }
    } else {
      browseError.value = e?.response?.data?.detail || e.message
    }
  } finally {
    browseLoading.value = false
  }
}
function selectCurrent() {
  if (browseData.value && !browseData.value.is_root) {
    folder.value = browseData.value.path
    browseDialog.value = false
    scan()
  }
}
async function useNative() {
  nativeLoading.value = true
  browseError.value = null
  try {
    const res = await api.nativeDialog()
    if (res.path) {
      folder.value = res.path
      browseDialog.value = false
      scan()
    }
  } catch (e) {
    browseError.value =
      e?.response?.status === 501
        ? 'System dialog not available on this server — use the in-app browser below.'
        : e?.response?.data?.detail || e.message
  } finally {
    nativeLoading.value = false
  }
}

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
