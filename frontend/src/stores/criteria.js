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
    async refreshSets() {
      this.sets = (await api.listSets()).sets
    },
    // --- presets -----------------------------------------------------------
    async switchTo(setId) {
      // Make the chosen preset active and load it as the working copy. Any
      // unsaved edits to the previous preset are discarded (the Save button
      // commits them); switching is a deliberate "load this preset" action.
      this.error = null
      try {
        await api.activateSet(setId)
        const data = await api.getSet(setId)
        this.setId = data.id
        this.doc = data.document
        await this.refreshSets()
        return true
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
        return false
      }
    },
    async saveAsPreset(name) {
      // Persist the current working copy as a NEW preset and switch to it.
      this.error = null
      try {
        const doc = { ...this.doc, name }
        const { id } = await api.createSet(doc, true)
        this.setId = id
        this.doc = doc
        await this.refreshSets()
        return id
      } catch (e) {
        this.error = e?.response?.data?.detail || JSON.stringify(e?.response?.data) || e.message
        return null
      }
    },
    async renameCurrent(name) {
      this.error = null
      this.doc.name = name
      try {
        await api.updateSet(this.setId, this.doc)
        await this.refreshSets()
        return true
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
        return false
      }
    },
    async deletePreset(setId) {
      this.error = null
      try {
        await api.deleteSet(setId)
        // If we deleted the open preset, fall back to whatever is active now.
        if (setId === this.setId) await this.loadActive()
        else await this.refreshSets()
        return true
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
        return false
      }
    },
    async newFromTemplate(templateId, name = null) {
      this.error = null
      try {
        const data = await api.createFromTemplate(templateId, name, true)
        this.setId = data.id
        this.doc = data.document
        await this.refreshSets()
        return data.id
      } catch (e) {
        this.error = e?.response?.data?.detail || e.message
        return null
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
    addSuggested(suggestions) {
      // Merge AI suggestions into the working doc, skipping duplicates by name.
      const now = new Date().toISOString()
      const existing = new Set(this.doc.criteria.map((c) => c.name.trim().toLowerCase()))
      let added = 0
      for (const s of suggestions) {
        if (existing.has(s.name.trim().toLowerCase())) continue
        const c = {
          id: newId(),
          name: s.name,
          type: s.type,
          enabled: true,
          weight: s.weight ?? 0.2,
          direction: s.direction ?? 'higher',
          threshold: s.threshold ?? 0,
          threshold_mode: s.threshold_mode ?? 'penalty',
          created_at: now,
          updated_at: now,
        }
        if (s.type === 'technical') {
          c.metric_key = s.metric_key
          c.params = s.params ?? {}
        } else {
          c.prompt_pos = s.prompt_pos
          c.prompt_neg = s.prompt_neg ?? null
        }
        this.doc.criteria.push(c)
        existing.add(s.name.trim().toLowerCase())
        added++
      }
      return added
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
