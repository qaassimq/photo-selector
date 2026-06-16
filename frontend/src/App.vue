<template>
  <v-app>
    <v-app-bar color="surface" flat border>
      <v-app-bar-nav-icon icon="mdi-image-multiple" />
      <v-app-bar-title class="font-weight-medium">Photo Culling Tool</v-app-bar-title>
      <v-spacer />
      <v-chip v-if="health" size="small" :color="health.device === 'cuda' ? 'primary' : 'secondary'" variant="tonal" class="mr-2">
        {{ health.device.toUpperCase() }} · {{ health.openclip_available ? 'CLIP' : 'stub' }}
      </v-chip>
      <v-btn :icon="dark ? 'mdi-weather-night' : 'mdi-weather-sunny'" @click="toggleTheme" aria-label="Toggle theme" />
    </v-app-bar>

    <v-navigation-drawer rail permanent>
      <v-list nav>
        <v-list-item prepend-icon="mdi-folder-image" title="Import" to="/" aria-label="Import" />
        <v-list-item prepend-icon="mdi-tune-variant" title="Criteria" to="/criteria" aria-label="Criteria" />
        <v-list-item
          prepend-icon="mdi-format-list-numbered"
          title="Results"
          :disabled="!lastRunId"
          :to="lastRunId ? `/results/${lastRunId}` : ''"
          aria-label="Results"
        />
      </v-list>
    </v-navigation-drawer>

    <v-main>
      <v-container fluid class="pa-6" style="max-width: 1500px">
        <router-view />
      </v-container>
    </v-main>
  </v-app>
</template>

<script setup>
import { ref, onMounted, computed } from 'vue'
import { useTheme } from 'vuetify'
import { api } from './api/client'

const theme = useTheme()
const dark = ref(false)
const health = ref(null)
const lastRunId = computed(() => localStorage.getItem('lastRunId'))

function toggleTheme() {
  dark.value = !dark.value
  theme.global.name.value = dark.value ? 'md3Dark' : 'md3Light'
}

onMounted(async () => {
  try {
    health.value = await api.health()
  } catch (e) {
    /* backend may still be starting */
  }
})
</script>
