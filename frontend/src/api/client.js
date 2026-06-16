// Typed-ish fetch wrapper around the backend REST/SSE API (plan §9.2).
import axios from 'axios'

const http = axios.create({ baseURL: '/api', timeout: 60000 })

export const api = {
  health: () => http.get('/health').then((r) => r.data),

  // criteria sets
  listSets: () => http.get('/criteria-sets').then((r) => r.data),
  getActive: () => http.get('/criteria-sets/active').then((r) => r.data),
  getSet: (id) => http.get(`/criteria-sets/${id}`).then((r) => r.data),
  createSet: (doc, activate = false) =>
    http.post(`/criteria-sets?activate=${activate}`, doc).then((r) => r.data),
  updateSet: (id, doc) => http.put(`/criteria-sets/${id}`, doc).then((r) => r.data),
  activateSet: (id) => http.post(`/criteria-sets/${id}/activate`).then((r) => r.data),
  deleteSet: (id) => http.delete(`/criteria-sets/${id}`).then((r) => r.data),
  exportSetUrl: (id) => `/api/criteria-sets/${id}/export`,
  importSet: (doc, activate = false) =>
    http.post(`/criteria-sets/import?activate=${activate}`, { document: doc }).then((r) => r.data),

  // runs
  scanPreview: (folder_path) => http.post('/scan/preview', { folder_path }).then((r) => r.data),
  startRun: (folder_path, criteria_set_id = null) =>
    http.post('/runs', { folder_path, criteria_set_id }).then((r) => r.data),
  getRun: (id) => http.get(`/runs/${id}`).then((r) => r.data),
  getResults: (id, includeGated = true) =>
    http.get(`/runs/${id}/results?include_gated=${includeGated}`).then((r) => r.data),
  rescore: (id) => http.post(`/runs/${id}/rescore`).then((r) => r.data),
  exportRunUrl: (id, format = 'json', shortlistOnly = false) =>
    `/api/runs/${id}/export?format=${format}&shortlist_only=${shortlistOnly}`,

  progressSource: (id) => new EventSource(`/api/runs/${id}/progress`),
}
