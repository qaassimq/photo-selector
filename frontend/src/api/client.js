// Typed-ish fetch wrapper around the backend REST/SSE API (plan §9.2).
import axios from 'axios'

const http = axios.create({ baseURL: '/api', timeout: 60000 })

export const api = {
  health: () => http.get('/health').then((r) => r.data),

  // criteria sets ("presets")
  listSets: () => http.get('/criteria-sets').then((r) => r.data),
  getActive: () => http.get('/criteria-sets/active').then((r) => r.data),
  getSet: (id) => http.get(`/criteria-sets/${id}`).then((r) => r.data),
  listTemplates: () => http.get('/criteria-sets/templates').then((r) => r.data),
  createFromTemplate: (templateId, name = null, activate = true) => {
    const q = new URLSearchParams({ activate })
    if (name) q.append('name', name)
    return http.post(`/criteria-sets/templates/${templateId}?${q.toString()}`).then((r) => r.data)
  },
  createSet: (doc, activate = false) =>
    http.post(`/criteria-sets?activate=${activate}`, doc).then((r) => r.data),
  updateSet: (id, doc) => http.put(`/criteria-sets/${id}`, doc).then((r) => r.data),
  activateSet: (id) => http.post(`/criteria-sets/${id}/activate`).then((r) => r.data),
  deleteSet: (id) => http.delete(`/criteria-sets/${id}`).then((r) => r.data),
  exportSetUrl: (id) => `/api/criteria-sets/${id}/export`,
  importSet: (doc, activate = false) =>
    http.post(`/criteria-sets/import?activate=${activate}`, { document: doc }).then((r) => r.data),

  // AI criteria suggestion
  suggestFromPhoto: (file, setId = null, topK = 6) => {
    const fd = new FormData()
    fd.append('file', file)
    const q = new URLSearchParams({ top_k: topK })
    if (setId) q.append('set_id', setId)
    return http
      .post(`/suggest-criteria?${q.toString()}`, fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 180000,
      })
      .then((r) => r.data)
  },

  // folder picker
  fsList: (path = null) =>
    http.get('/fs/list', { params: path ? { path } : {} }).then((r) => r.data),
  nativeDialog: () => http.post('/fs/native-dialog', null, { timeout: 600000 }).then((r) => r.data),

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
