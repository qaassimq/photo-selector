import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { createVuetify } from 'vuetify'
import * as components from 'vuetify/components'
import * as directives from 'vuetify/directives'
import 'vuetify/styles'
import '@mdi/font/css/materialdesignicons.css'

import App from './App.vue'
import router from './router'
import { md3Light, md3Dark } from './theme/md3'

const vuetify = createVuetify({
  components,
  directives,
  theme: {
    defaultTheme: 'md3Light',
    themes: { md3Light, md3Dark },
  },
  defaults: {
    VCard: { rounded: 'lg' },
    VBtn: { rounded: 'lg' },
    VTextField: { variant: 'outlined', density: 'comfortable' },
    VSelect: { variant: 'outlined', density: 'comfortable' },
  },
})

createApp(App).use(createPinia()).use(router).use(vuetify).mount('#app')
