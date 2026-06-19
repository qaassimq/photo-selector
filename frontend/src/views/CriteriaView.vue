<template>
  <div>
    <div class="d-flex align-center mb-1">
      <h1 class="text-h4">Criteria</h1>
      <v-spacer />
      <v-btn variant="text" prepend-icon="mdi-download" :href="exportUrl" class="mr-2">Export</v-btn>
      <v-btn color="primary" prepend-icon="mdi-robot-happy" class="mr-2" @click="openSuggest">
        Suggest from photo
      </v-btn>
      <v-btn variant="tonal" prepend-icon="mdi-camera-iris" class="mr-2" @click="add('technical')">
        Add technical
      </v-btn>
      <v-btn variant="tonal" prepend-icon="mdi-text-search" @click="add('semantic')">Add semantic</v-btn>
    </div>
    <p class="text-body-1 text-medium-emphasis mb-4">
      Add, edit, weight, and threshold any criterion. Weight is the contribution to the overall
      score (normalized across enabled criteria). Threshold 0 = off.
    </p>

    <!-- Preset bar: a preset is a saved, named criteria set for an event type -->
    <v-card border flat class="pa-3 mb-6">
      <div class="d-flex align-center flex-wrap ga-3">
        <v-icon icon="mdi-bookmark-multiple" color="primary" />
        <v-select
          :model-value="store.setId"
          :items="presetItems"
          label="Preset"
          density="compact"
          hide-details
          style="min-width: 240px; max-width: 340px"
          @update:model-value="onSwitch"
        />
        <v-btn variant="tonal" prepend-icon="mdi-shape-plus" @click="openTemplates">
          New from template
        </v-btn>
        <v-btn variant="text" prepend-icon="mdi-content-save-plus" @click="openSaveAs">
          Save as preset
        </v-btn>
        <v-spacer />
        <span class="text-caption text-medium-emphasis">{{ store.sets.length }} presets</span>
        <v-menu>
          <template #activator="{ props }">
            <v-btn variant="text" icon="mdi-dots-vertical" v-bind="props" aria-label="Preset actions" />
          </template>
          <v-list density="compact">
            <v-list-item prepend-icon="mdi-rename-box" title="Rename" @click="openRename" />
            <v-list-item prepend-icon="mdi-content-copy" title="Duplicate" @click="openDuplicate" />
            <v-divider />
            <v-list-item
              prepend-icon="mdi-delete"
              title="Delete"
              base-color="error"
              :disabled="store.sets.length <= 1"
              @click="openDeletePreset"
            />
          </v-list>
        </v-menu>
      </div>
    </v-card>

    <v-alert v-if="store.error" type="error" variant="tonal" class="mb-4" :text="store.error" />

    <v-row>
      <v-col v-for="c in criteria" :key="c.id" cols="12" md="6">
        <v-card border flat class="pa-4">
          <div class="d-flex align-center mb-2">
            <v-icon :icon="c.type === 'semantic' ? 'mdi-text-search' : 'mdi-camera-iris'" class="mr-2" />
            <span class="text-subtitle-1 font-weight-medium">{{ c.name }}</span>
            <v-chip size="x-small" class="ml-2" variant="outlined">{{ c.type }}</v-chip>
            <v-spacer />
            <v-switch
              v-model="c.enabled"
              color="primary"
              density="compact"
              hide-details
              inset
              :aria-label="`Enable ${c.name}`"
            />
          </div>

          <div class="text-caption text-medium-emphasis mb-1">
            Weight: {{ Math.round(c.weight * 100) }}
          </div>
          <v-slider
            :model-value="Math.round(c.weight * 100)"
            @update:model-value="(v) => (c.weight = Math.max(1, v) / 100)"
            :min="1"
            :max="100"
            :step="1"
            color="primary"
            hide-details
            thumb-label
            :aria-label="`Weight for ${c.name}`"
          />

          <div class="d-flex ga-2 mt-3">
            <v-chip size="small" variant="tonal" :color="c.direction === 'higher' ? 'success' : 'warning'">
              {{ c.direction === 'higher' ? 'Higher better' : 'Lower better' }}
            </v-chip>
            <v-chip size="small" variant="outlined">
              {{ c.threshold > 0 ? `${c.threshold_mode} @ ${c.threshold}` : 'no threshold' }}
            </v-chip>
            <v-spacer />
            <v-btn size="small" variant="text" icon="mdi-pencil" @click="edit(c)" :aria-label="`Edit ${c.name}`" />
            <v-btn size="small" variant="text" icon="mdi-delete" color="error" @click="confirmDelete(c)" :aria-label="`Delete ${c.name}`" />
          </div>
        </v-card>
      </v-col>
    </v-row>

    <div class="d-flex mt-6">
      <v-spacer />
      <v-btn color="primary" size="large" prepend-icon="mdi-content-save" :loading="saving" @click="save">
        Save criteria
      </v-btn>
    </div>

    <!-- Edit dialog -->
    <v-dialog v-model="dialog" max-width="560">
      <v-card v-if="editing" class="pa-2">
        <v-card-title>Edit criterion</v-card-title>
        <v-card-text>
          <v-text-field v-model="editing.name" label="Name" class="mb-2" />
          <template v-if="editing.type === 'technical'">
            <v-select
              v-model="editing.metric_key"
              :items="['sharpness', 'exposure', 'contrast']"
              label="Metric"
              class="mb-2"
            />
          </template>
          <template v-else>
            <v-textarea v-model="editing.prompt_pos" label="Positive prompt" rows="2" auto-grow class="mb-2" />
            <v-textarea
              v-model="negText"
              label="Negative prompt (optional, contrasting)"
              rows="2"
              auto-grow
              class="mb-2"
            />
          </template>
          <v-select
            v-model="editing.direction"
            :items="[{ title: 'Higher is better', value: 'higher' }, { title: 'Lower is better', value: 'lower' }]"
            label="Direction"
            class="mb-2"
          />
          <div class="text-caption text-medium-emphasis">Threshold: {{ editing.threshold }} (0 = off)</div>
          <v-slider v-model="editing.threshold" :min="0" :max="100" :step="1" thumb-label hide-details class="mb-2" />
          <v-btn-toggle v-model="editing.threshold_mode" mandatory divided variant="outlined" density="comfortable">
            <v-btn value="gate">Gate (exclude)</v-btn>
            <v-btn value="penalty">Penalty (×0.5)</v-btn>
          </v-btn-toggle>
        </v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="dialog = false">Done</v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <!-- Delete confirm -->
    <v-dialog v-model="deleteDialog" max-width="420">
      <v-card class="pa-2">
        <v-card-title>Delete criterion?</v-card-title>
        <v-card-text>“{{ toDelete?.name }}” will be removed from the active set.</v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="deleteDialog = false">Cancel</v-btn>
          <v-btn color="error" variant="tonal" @click="doDelete">Delete</v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <!-- AI suggest-from-photo dialog -->
    <v-dialog v-model="suggestDialog" max-width="720" scrollable>
      <v-card class="pa-2">
        <v-card-title class="d-flex align-center">
          <v-icon icon="mdi-robot-happy" class="mr-2" />
          Suggest criteria from a photo
        </v-card-title>
        <v-card-subtitle>
          Upload one representative frame. The CLIP model ranks it against an
          event-photography library and proposes matching criteria.
        </v-card-subtitle>
        <v-card-text>
          <div class="d-flex ga-3 align-center mb-3">
            <v-file-input
              v-model="suggestFile"
              accept="image/*,.cr2,.cr3,.nef,.arw,.raf,.dng"
              label="Sample photo"
              prepend-icon="mdi-image"
              density="comfortable"
              hide-details
              show-size
              style="flex: 1"
            />
            <v-btn color="primary" :loading="analyzing" :disabled="!suggestFile" @click="runSuggest">
              Analyze
            </v-btn>
          </div>

          <v-alert v-if="suggestError" type="error" variant="tonal" class="mb-3" :text="suggestError" />
          <v-alert
            v-if="result && !result.is_real_model"
            type="warning"
            variant="tonal"
            class="mb-3"
            text="The real CLIP model isn't active (stub backend) — semantic matches are not meaningful. Install the ML stack for real suggestions."
          />

          <div v-if="previewUrl" class="d-flex ga-4 mb-2">
            <v-img :src="previewUrl" max-width="160" max-height="120" cover rounded class="border" />
            <div v-if="result" class="text-caption text-medium-emphasis align-self-center">
              Model: {{ result.model }}<br />
              Select the suggestions to add, then “Add selected”.
            </div>
          </div>

          <template v-if="result">
            <div class="text-overline mt-2">Semantic matches</div>
            <v-list density="comfortable" select-strategy="classic" class="py-0">
              <v-list-item
                v-for="s in result.semantic"
                :key="'sem-' + s.name"
                @click="toggle(s)"
              >
                <template #prepend>
                  <v-checkbox-btn :model-value="isSelected(s)" @click.stop="toggle(s)" />
                </template>
                <v-list-item-title>
                  {{ s.name }}
                  <v-chip size="x-small" variant="outlined" class="ml-1">{{ s.category }}</v-chip>
                </v-list-item-title>
                <v-list-item-subtitle>“{{ s.prompt_pos }}”</v-list-item-subtitle>
                <template #append>
                  <v-chip size="small" :color="confColor(s.confidence)" variant="tonal">
                    {{ s.confidence }}%
                  </v-chip>
                </template>
              </v-list-item>
            </v-list>

            <div class="text-overline mt-3">Recommended technical</div>
            <v-list density="comfortable" class="py-0">
              <v-list-item v-for="s in result.technical" :key="'tech-' + s.name" @click="toggle(s)">
                <template #prepend>
                  <v-checkbox-btn :model-value="isSelected(s)" @click.stop="toggle(s)" />
                </template>
                <v-list-item-title>{{ s.name }}</v-list-item-title>
                <v-list-item-subtitle>{{ s.reading }} — {{ s.rationale }}</v-list-item-subtitle>
              </v-list-item>
            </v-list>
          </template>
        </v-card-text>
        <v-card-actions>
          <span class="text-caption text-medium-emphasis ml-2">{{ selected.length }} selected</span>
          <v-spacer />
          <v-btn variant="text" @click="suggestDialog = false">Close</v-btn>
          <v-btn color="primary" variant="tonal" :disabled="!selected.length" @click="addSelected">
            Add selected
          </v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <!-- New from template -->
    <v-dialog v-model="templatesDialog" max-width="640" scrollable>
      <v-card class="pa-2">
        <v-card-title class="d-flex align-center">
          <v-icon icon="mdi-shape-plus" class="mr-2" />
          New preset from event template
        </v-card-title>
        <v-card-subtitle>
          Creates a new, fully editable preset and makes it active. Tweak it afterward like any other.
        </v-card-subtitle>
        <v-card-text>
          <v-list lines="two" density="comfortable">
            <v-list-item v-for="t in templates" :key="t.id" class="px-2">
              <v-list-item-title class="font-weight-medium">
                {{ t.name }}
                <v-chip size="x-small" variant="outlined" class="ml-1">{{ t.criteria_count }} criteria</v-chip>
              </v-list-item-title>
              <v-list-item-subtitle>{{ t.description }}</v-list-item-subtitle>
              <template #append>
                <v-btn color="primary" variant="tonal" size="small" :loading="busy" @click="useTemplate(t)">
                  Use
                </v-btn>
              </template>
            </v-list-item>
          </v-list>
        </v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="templatesDialog = false">Close</v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <!-- Name a preset (save as / rename / duplicate) -->
    <v-dialog v-model="nameDialog.open" max-width="460">
      <v-card class="pa-2">
        <v-card-title>{{ nameDialog.title }}</v-card-title>
        <v-card-text>
          <v-text-field
            v-model="nameDialog.value"
            label="Preset name"
            autofocus
            hide-details
            @keyup.enter="confirmName"
          />
        </v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="nameDialog.open = false">Cancel</v-btn>
          <v-btn color="primary" variant="tonal" :loading="busy" :disabled="!nameDialog.value.trim()" @click="confirmName">
            {{ nameDialog.confirmText }}
          </v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <!-- Delete preset confirm -->
    <v-dialog v-model="deletePresetDialog" max-width="440">
      <v-card class="pa-2">
        <v-card-title>Delete preset?</v-card-title>
        <v-card-text>
          “{{ store.doc?.name }}” and its criteria will be permanently removed. Past run results are
          unaffected (each run keeps its own snapshot).
        </v-card-text>
        <v-card-actions>
          <v-spacer />
          <v-btn variant="text" @click="deletePresetDialog = false">Cancel</v-btn>
          <v-btn color="error" variant="tonal" :loading="busy" @click="doDeletePreset">Delete</v-btn>
        </v-card-actions>
      </v-card>
    </v-dialog>

    <v-snackbar v-model="snackbar" :timeout="2500" color="success">{{ snackbarText }}</v-snackbar>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted } from 'vue'
import { api } from '../api/client'
import { useCriteriaStore } from '../stores/criteria'

const store = useCriteriaStore()
const criteria = computed(() => store.criteria)
const exportUrl = computed(() => (store.setId ? api.exportSetUrl(store.setId) : '#'))

// --- presets ---
const presetItems = computed(() => store.sets.map((s) => ({ title: s.name, value: s.id })))
const busy = ref(false)
const templatesDialog = ref(false)
const templates = ref([])
const deletePresetDialog = ref(false)
const nameDialog = reactive({ open: false, title: '', value: '', confirmText: 'Save', action: null })

async function onSwitch(setId) {
  if (!setId || setId === store.setId) return
  busy.value = true
  const ok = await store.switchTo(setId)
  busy.value = false
  if (ok) flash(`Switched to “${store.doc.name}”`)
}

async function openTemplates() {
  templatesDialog.value = true
  if (!templates.value.length) {
    try {
      templates.value = (await api.listTemplates()).templates
    } catch (e) {
      store.error = e?.response?.data?.detail || e.message
    }
  }
}
async function useTemplate(t) {
  busy.value = true
  const id = await store.newFromTemplate(t.id)
  busy.value = false
  if (id) {
    templatesDialog.value = false
    flash(`Created “${store.doc.name}” — edit and Save anytime`)
  }
}

function promptName({ title, value, confirmText, action }) {
  nameDialog.title = title
  nameDialog.value = value || ''
  nameDialog.confirmText = confirmText || 'Save'
  nameDialog.action = action
  nameDialog.open = true
}
const openSaveAs = () =>
  promptName({ title: 'Save as new preset', value: store.doc?.name || '', confirmText: 'Create',
    action: (v) => store.saveAsPreset(v) })
const openRename = () =>
  promptName({ title: 'Rename preset', value: store.doc?.name || '', confirmText: 'Rename',
    action: (v) => store.renameCurrent(v) })
const openDuplicate = () =>
  promptName({ title: 'Duplicate preset', value: `${store.doc?.name || 'Preset'} copy`, confirmText: 'Duplicate',
    action: (v) => store.saveAsPreset(v) })

async function confirmName() {
  const v = nameDialog.value.trim()
  if (!v || !nameDialog.action) return
  busy.value = true
  const res = await nameDialog.action(v)
  busy.value = false
  if (res) {
    nameDialog.open = false
    flash(`Saved “${v}”`)
  }
}

function openDeletePreset() {
  deletePresetDialog.value = true
}
async function doDeletePreset() {
  const name = store.doc?.name
  busy.value = true
  const ok = await store.deletePreset(store.setId)
  busy.value = false
  if (ok) {
    deletePresetDialog.value = false
    flash(`Deleted “${name}”`)
  }
}

function flash(msg) {
  snackbarText.value = msg
  snackbar.value = true
}

const dialog = ref(false)
const editing = ref(null)
const deleteDialog = ref(false)
const toDelete = ref(null)
const saving = ref(false)
const snackbar = ref(false)
const snackbarText = ref('Criteria saved')

// AI suggest-from-photo state
const suggestDialog = ref(false)
const suggestFile = ref(null)
const analyzing = ref(false)
const suggestError = ref(null)
const result = ref(null)
const previewUrl = ref(null)
const selected = ref([])

const negText = computed({
  get: () => editing.value?.prompt_neg ?? '',
  set: (v) => {
    if (editing.value) editing.value.prompt_neg = v && v.trim() ? v : null
  },
})

function add(type) {
  const c = store.addCriterion(type)
  edit(c)
}
function edit(c) {
  editing.value = c
  dialog.value = true
}
function confirmDelete(c) {
  toDelete.value = c
  deleteDialog.value = true
}
function doDelete() {
  store.removeCriterion(toDelete.value.id)
  deleteDialog.value = false
}
async function save() {
  saving.value = true
  const ok = await store.save()
  saving.value = false
  if (ok) {
    snackbarText.value = 'Criteria saved'
    snackbar.value = true
  }
}

// --- AI suggest-from-photo ---
function openSuggest() {
  suggestDialog.value = true
}
function confColor(v) {
  return v >= 60 ? 'success' : v >= 35 ? 'primary' : 'warning'
}
function selKey(s) {
  return `${s.type}:${s.name}`
}
function isSelected(s) {
  return selected.value.some((x) => selKey(x) === selKey(s))
}
function toggle(s) {
  const i = selected.value.findIndex((x) => selKey(x) === selKey(s))
  if (i >= 0) selected.value.splice(i, 1)
  else selected.value.push(s)
}
async function runSuggest() {
  suggestError.value = null
  result.value = null
  selected.value = []
  let f = suggestFile.value
  if (Array.isArray(f)) f = f[0]
  if (!f) return
  if (previewUrl.value) URL.revokeObjectURL(previewUrl.value)
  previewUrl.value = URL.createObjectURL(f)
  analyzing.value = true
  try {
    result.value = await api.suggestFromPhoto(f, store.setId, 6)
    selected.value = result.value.semantic.filter((s) => s.confidence >= 45)
  } catch (e) {
    suggestError.value = e?.response?.data?.detail || e.message
  } finally {
    analyzing.value = false
  }
}
function addSelected() {
  const n = store.addSuggested(selected.value)
  snackbarText.value = n ? `Added ${n} criteria — remember to Save` : 'Those criteria already exist'
  snackbar.value = true
  suggestDialog.value = false
}

onMounted(() => {
  if (!store.doc) store.loadActive()
})
</script>
