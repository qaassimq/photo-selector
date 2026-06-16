import { defineStore } from 'pinia'
import { api } from '../api/client'

export const useResultsStore = defineStore('results', {
  state: () => ({
    runId: null,
    progress: null,
    data: null,
    loading: false,
    error: null,
  }),
  actions: {
    async fetchResults(runId) {
      this.loading = true
      this.error = null
      try {
        this.runId = runId
        this.data = await api.getResults(runId, true)
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
      } finally {
        this.loading = false
      }
    },
    async rescore() {
      if (!this.runId) return
      this.data = await api.rescore(this.runId)
    },
  },
})
