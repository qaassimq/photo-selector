import { defineStore } from 'pinia'
import { api } from '../api/client'

function newId() {
  return 'c-' + Math.random().toString(36).slice(2, 12)
}

export const useCriteriaStore = defineStore('criteria', {
  state: () => ({
    setId: null,
    doc: null, // { schema_version, name, criteria: [...] }
    sets: [],
    loading: false,
    error: null,
  }),
  getters: {
    criteria: (s) => (s.doc ? s.doc.criteria : []),
    enabledCount: (s) => (s.doc ? s.doc.criteria.filter((c) => c.enabled).length : 0),
  },
  actions: {
    async loadActive() {
      this.loading = true
      this.error = null
      try {
        const data = await api.getActive()
        this.setId = data.id
        this.doc = data.document
        this.sets = (await api.listSets()).sets
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
      } finally {
        this.loading = false
      }
    },
    addCriterion(type = 'technical') {
      const now = new Date().toISOString()
      const base = {
        id: newId(),
        name: type === 'semantic' ? 'New semantic criterion' : 'New metric',
        type,
        enabled: true,
        weight: 0.2,
        direction: 'higher',
        threshold: 0,
        threshold_mode: 'penalty',
        created_at: now,
        updated_at: now,
      }
      if (type === 'technical') {
        base.metric_key = 'sharpness'
        base.params = {}
      } else {
        base.prompt_pos = ''
        base.prompt_neg = null
      }
      this.doc.criteria.push(base)
      return base
    },
    removeCriterion(id) {
      this.doc.criteria = this.doc.criteria.filter((c) => c.id !== id)
    },
    async save() {
      this.error = null
      try {
        await api.updateSet(this.setId, this.doc)
        return true
      } catch (e) {
        this.error = e?.response?.data?.detail || JSON.stringify(e?.response?.data) || e.message
        return false
      }
    },
  },
})
