import { createRouter, createWebHashHistory } from 'vue-router'
import ImportView from './views/ImportView.vue'
import CriteriaView from './views/CriteriaView.vue'
import ProgressView from './views/ProgressView.vue'
import ResultsView from './views/ResultsView.vue'

const routes = [
  { path: '/', name: 'import', component: ImportView },
  { path: '/criteria', name: 'criteria', component: CriteriaView },
  { path: '/progress/:runId', name: 'progress', component: ProgressView, props: true },
  { path: '/results/:runId', name: 'results', component: ResultsView, props: true },
]

export default createRouter({ history: createWebHashHistory(), routes })
