<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import rawSchema from '../../../../data/config_schema.json'
import {
  formatDefault,
  renderYamlSnippet,
  type BreadcrumbItem,
  type ConfigNode,
  type ConfigSchemaData,
  type SearchHit,
} from './types'

const REPO_BLOB = 'https://github.com/sgl-project/SpecForge/blob/main/'
const schema = rawSchema as unknown as ConfigSchemaData

const activeScope = ref<'run' | 'draft'>('draft')
const selectedNodeId = ref<string>(schema.roots.draft)
const trail = ref<BreadcrumbItem[]>([
  { nodeId: schema.roots.draft, label: schema.nodes[schema.roots.draft].name },
])
const searchQuery = ref('')
const highlightedField = ref<string | null>(null)
const copied = ref(false)
const showYaml = ref(true)
const tableWrap = ref<HTMLElement | null>(null)

const currentNode = computed<ConfigNode>(() => schema.nodes[selectedNodeId.value])

const scopeCounts = computed(() => {
  const all = Object.values(schema.nodes)
  const runNodes = all.filter((n) => n.scope === 'run')
  const draftNodes = all.filter((n) => n.scope === 'draft')
  const totalFields = all.reduce((acc, n) => acc + n.fields.length, 0)
  return {
    run: runNodes.length,
    draft: draftNodes.length,
    totalFields,
  }
})

interface SidebarGroup {
  title: string
  nodes: ConfigNode[]
}

const sidebarGroups = computed<SidebarGroup[]>(() => {
  const inScope = Object.values(schema.nodes).filter((n) => n.scope === activeScope.value)
  if (activeScope.value === 'run') {
    const root = inScope.filter((n) => n.category === 'Root')
    const sections = inScope
      .filter((n) => n.category !== 'Root')
      .sort((a, b) => a.name.localeCompare(b.name))
    return [
      { title: 'Root', nodes: root },
      { title: 'Sections', nodes: sections },
    ]
  }

  const root = inScope.filter((n) => n.category === 'Root')
  const archs = inScope
    .filter((n) => n.category.startsWith('Architecture'))
    .sort((a, b) => a.name.localeCompare(b.name))
  const components = inScope
    .filter((n) => n.category.startsWith('Component'))
    .sort((a, b) => a.name.localeCompare(b.name))
  const nested = inScope
    .filter((n) => n.category === 'Draft Node')
    .sort((a, b) => a.name.localeCompare(b.name))

  const groups: SidebarGroup[] = [
    { title: 'Root', nodes: root },
    { title: 'Architectures (spec_config)', nodes: archs },
    { title: 'Components', nodes: components },
  ]
  if (nested.length > 0) {
    groups.push({ title: 'Nested Nodes', nodes: nested })
  }
  return groups
})

const searchResults = computed<SearchHit[]>(() => {
  const q = searchQuery.value.trim().toLowerCase()
  if (!q) return []
  const hits: SearchHit[] = []
  for (const node of Object.values(schema.nodes)) {
    for (const field of node.fields) {
      const hay = `${node.name} ${node.className} ${field.name} ${field.type} ${field.description}`.toLowerCase()
      if (hay.includes(q)) {
        hits.push({
          nodeId: node.id,
          scope: node.scope,
          nodeName: node.name,
          category: node.category,
          fieldName: field.name,
          fieldType: field.type,
          description: field.description,
        })
      }
      if (hits.length >= 40) return hits
    }
  }
  return hits
})

const yamlPreview = computed(() => renderYamlSnippet(currentNode.value, schema.nodes))

function switchScope(scope: 'run' | 'draft') {
  activeScope.value = scope
  const rootId = schema.roots[scope]
  selectedNodeId.value = rootId
  trail.value = [{ nodeId: rootId, label: schema.nodes[rootId].name }]
  highlightedField.value = null
}

function selectFromSidebar(node: ConfigNode) {
  selectedNodeId.value = node.id
  const rootId = schema.roots[node.scope]
  if (node.id === rootId) {
    trail.value = [{ nodeId: rootId, label: schema.nodes[rootId].name }]
  } else {
    trail.value = [
      { nodeId: rootId, label: schema.nodes[rootId].name },
      { nodeId: node.id, label: node.name },
    ]
  }
  highlightedField.value = null
}

function drillDown(nodeId: string, label?: string) {
  const target = schema.nodes[nodeId]
  if (!target) return
  activeScope.value = target.scope
  selectedNodeId.value = nodeId
  const existingIdx = trail.value.findIndex((item) => item.nodeId === nodeId)
  if (existingIdx >= 0) {
    trail.value = trail.value.slice(0, existingIdx + 1)
  } else {
    trail.value = [...trail.value, { nodeId, label: label || target.name }]
  }
  highlightedField.value = null
}

function jumpToBreadcrumb(index: number) {
  const target = trail.value[index]
  if (!target) return
  selectedNodeId.value = target.nodeId
  trail.value = trail.value.slice(0, index + 1)
  highlightedField.value = null
}

function goBack() {
  if (trail.value.length > 1) {
    jumpToBreadcrumb(trail.value.length - 2)
  }
}

async function selectSearchHit(hit: SearchHit) {
  activeScope.value = hit.scope
  const target = schema.nodes[hit.nodeId]
  selectFromSidebar(target)
  highlightedField.value = hit.fieldName
  searchQuery.value = ''
  await nextTick()
  tableWrap.value?.querySelector('tr.highlighted')?.scrollIntoView({ block: 'center' })
}

async function copyYaml() {
  try {
    await navigator.clipboard.writeText(yamlPreview.value)
    copied.value = true
    setTimeout(() => {
      copied.value = false
    }, 1500)
  } catch {
    copied.value = false
  }
}

watch(selectedNodeId, () => {
  copied.value = false
})
</script>

<template>
  <div class="ce-root">
    <!-- Compact single-row top bar -->
    <div class="ce-topbar">
      <div class="ce-brand">
        <h1 class="ce-page-title">Config Explorer</h1>
        <span class="ce-page-hint">Click any sub-module chip to drill down</span>
      </div>

      <div class="ce-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          :aria-selected="activeScope === 'draft'"
          :class="['ce-tab', { active: activeScope === 'draft' }]"
          @click="switchScope('draft')"
        >
          Draft Config
          <span class="ce-count">{{ scopeCounts.draft }}</span>
        </button>
        <button
          type="button"
          role="tab"
          :aria-selected="activeScope === 'run'"
          :class="['ce-tab', { active: activeScope === 'run' }]"
          @click="switchScope('run')"
        >
          Run Config
          <span class="ce-count">{{ scopeCounts.run }}</span>
        </button>
      </div>

      <div class="ce-search-wrap">
        <input
          v-model="searchQuery"
          type="search"
          class="ce-search"
          :placeholder="`Search ${scopeCounts.totalFields} parameters (e.g. context_window, pre_norm, swiglu_limit, learning_rate)...`"
          aria-label="Search configuration parameters"
        />
        <div v-if="searchQuery.trim()" class="ce-search-dropdown">
          <div v-if="searchResults.length === 0" class="ce-search-empty">
            No matching parameters found.
          </div>
          <button
            v-for="hit in searchResults"
            :key="`${hit.nodeId}.${hit.fieldName}`"
            type="button"
            class="ce-search-hit"
            @click="selectSearchHit(hit)"
          >
            <div class="ce-hit-top">
              <span class="ce-hit-field">{{ hit.fieldName }}</span>
              <span class="ce-hit-type">{{ hit.fieldType }}</span>
              <span class="ce-hit-scope">{{ hit.scope }}</span>
            </div>
            <div class="ce-hit-meta">
              <strong>{{ hit.nodeName }}</strong>
              <span v-if="hit.description"> · {{ hit.description }}</span>
            </div>
          </button>
        </div>
      </div>

      <button
        type="button"
        class="ce-yaml-toggle"
        @click="showYaml = !showYaml"
      >
        {{ showYaml ? 'Hide YAML' : 'Show YAML' }}
      </button>
    </div>

    <!-- Full-viewport widescreen workspace -->
    <div :class="['ce-workspace', { 'no-yaml': !showYaml }]">
      <!-- Left: module tree -->
      <aside class="ce-sidebar" aria-label="Configuration modules">
        <div v-for="group in sidebarGroups" :key="group.title" class="ce-group">
          <div class="ce-group-title">{{ group.title }}</div>
          <button
            v-for="node in group.nodes"
            :key="node.id"
            type="button"
            :class="['ce-nav-item', { active: node.id === selectedNodeId }]"
            @click="selectFromSidebar(node)"
          >
            <span class="ce-nav-name">{{ node.name }}</span>
            <span class="ce-nav-count">{{ node.fields.length }}</span>
          </button>
        </div>
      </aside>

      <!-- Center: parameter table (no unnecessary wrapping) -->
      <main class="ce-detail">
        <div class="ce-header">
          <div class="ce-header-top">
            <div class="ce-breadcrumb-bar">
              <button
                v-if="trail.length > 1"
                type="button"
                class="ce-back-btn"
                @click="goBack"
              >
                ← Back
              </button>
              <nav class="ce-breadcrumbs" aria-label="Breadcrumb">
                <template v-for="(crumb, idx) in trail" :key="crumb.nodeId">
                  <span v-if="idx > 0" class="ce-sep">/</span>
                  <button
                    type="button"
                    :class="['ce-crumb', { current: idx === trail.length - 1 }]"
                    @click="jumpToBreadcrumb(idx)"
                  >
                    {{ crumb.label }}
                  </button>
                </template>
              </nav>
            </div>

            <div v-if="currentNode.sourcePath" class="ce-source">
              <code>{{ currentNode.className }}</code>
              <span> · </span>
              <a :href="REPO_BLOB + currentNode.sourcePath" target="_blank" rel="noopener">
                {{ currentNode.sourcePath }}
              </a>
            </div>
          </div>

          <div class="ce-title-row">
            <h2 class="ce-title">{{ currentNode.name }}</h2>
            <span class="ce-badge">{{ currentNode.category }}</span>
            <span v-if="currentNode.summary" class="ce-summary">— {{ currentNode.summary }}</span>
          </div>
        </div>

        <div ref="tableWrap" class="ce-table-wrap">
          <table class="ce-table">
            <thead>
              <tr>
                <th>Parameter</th>
                <th>Type</th>
                <th>Default</th>
                <th class="ce-th-wide">Details &amp; Sub-modules</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="field in currentNode.fields"
                :key="field.name"
                :class="{ highlighted: highlightedField === field.name }"
              >
                <td class="ce-col-nowrap">
                  <code class="ce-field-name">{{ field.name }}</code>
                  <span v-if="field.required" class="ce-req">req</span>
                </td>
                <td class="ce-col-type">
                  <div class="ce-type-row">
                    <code class="ce-type">{{ field.type }}</code>
                    <span
                      v-for="c in field.choices"
                      :key="String(c)"
                      class="ce-choice"
                    >
                      {{ formatDefault(c) }}
                    </span>
                  </div>
                </td>
                <td class="ce-col-nowrap">
                  <span v-if="field.derivedDefault !== null" class="ce-muted">← {{ field.derivedDefault }}</span>
                  <code v-else-if="!field.required" class="ce-default">{{ formatDefault(field.default) }}</code>
                  <span v-else class="ce-muted">—</span>
                </td>
                <td class="ce-col-desc">
                  <div class="ce-desc-inline">
                    <span v-if="field.description" class="ce-desc-text">{{ field.description }}</span>
                    <button
                      v-if="field.targetNode"
                      type="button"
                      class="ce-chip"
                      @click="drillDown(field.targetNode!, `${field.name} (${schema.nodes[field.targetNode!].name})`)"
                    >
                      {{ schema.nodes[field.targetNode].name }} →
                    </button>
                    <button
                      v-for="variant in field.variants"
                      :key="variant.nodeId"
                      type="button"
                      class="ce-chip"
                      @click="drillDown(variant.nodeId, `${field.name}: ${variant.label}`)"
                    >
                      {{ variant.label }} →
                    </button>
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </main>

      <!-- Right: side-by-side YAML preview pane -->
      <aside v-if="showYaml" class="ce-yaml-pane" aria-label="YAML skeleton">
        <div class="ce-yaml-header">
          <span>YAML Skeleton</span>
          <button type="button" class="ce-copy-btn" @click="copyYaml">
            {{ copied ? 'Copied' : 'Copy' }}
          </button>
        </div>
        <pre class="ce-yaml-pre"><code>{{ yamlPreview }}</code></pre>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.ce-root {
  width: 100%;
  max-width: none;
  margin: 0;
  padding: 14px 24px 24px;
  color: var(--vp-c-text-1);
  box-sizing: border-box;
}

.ce-root code {
  font-family: var(--vp-font-family-mono);
  font-size: 12.5px;
  padding: 2px 6px;
  border-radius: 5px;
  background: var(--vp-c-default-soft);
}

/* Compact single-row top bar */
.ce-topbar {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
  margin-bottom: 14px;
}

.ce-brand {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin-right: 4px;
}

.ce-page-title {
  margin: 0;
  font-size: 20px;
  line-height: 1.2;
  font-weight: 700;
  letter-spacing: -0.01em;
  white-space: nowrap;
}

.ce-page-hint {
  font-size: 12.5px;
  color: var(--vp-c-text-3);
  white-space: nowrap;
}

.ce-tabs {
  display: inline-flex;
  padding: 3px;
  border-radius: 9px;
  background: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  flex-shrink: 0;
}

.ce-tab {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 13px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--vp-c-text-2);
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}

.ce-tab.active {
  background: var(--vp-c-bg);
  color: var(--vp-c-brand-1);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
}

.ce-count {
  font-size: 11px;
  padding: 0 6px;
  border-radius: 999px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}

.ce-search-wrap {
  position: relative;
  flex: 1;
  min-width: 260px;
}

.ce-search {
  width: 100%;
  height: 36px;
  padding: 0 12px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-1);
  font-size: 13.5px;
  box-sizing: border-box;
}

.ce-search:focus {
  outline: none;
  border-color: var(--vp-c-brand-1);
  background: var(--vp-c-bg);
}

.ce-yaml-toggle {
  height: 36px;
  padding: 0 12px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 8px;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-2);
  font-size: 12.5px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
}

.ce-yaml-toggle:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.ce-search-dropdown {
  position: absolute;
  top: 42px;
  left: 0;
  right: 0;
  max-height: 380px;
  overflow-y: auto;
  z-index: 40;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg);
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.14);
}

.ce-search-empty {
  padding: 12px 14px;
  font-size: 13px;
  color: var(--vp-c-text-2);
}

.ce-search-hit {
  display: block;
  width: 100%;
  text-align: left;
  padding: 9px 14px;
  border: none;
  border-bottom: 1px solid var(--vp-c-divider);
  background: transparent;
  cursor: pointer;
}

.ce-search-hit:last-child {
  border-bottom: none;
}

.ce-search-hit:hover {
  background: var(--vp-c-bg-soft);
}

.ce-hit-top {
  display: flex;
  align-items: center;
  gap: 8px;
}

.ce-hit-field {
  font-family: var(--vp-font-family-mono);
  font-weight: 600;
  font-size: 13px;
  color: var(--vp-c-brand-1);
}

.ce-hit-type {
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.ce-hit-scope {
  margin-left: auto;
  font-size: 11px;
  text-transform: uppercase;
  padding: 1px 6px;
  border-radius: 4px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}

.ce-hit-meta {
  margin-top: 2px;
  font-size: 12px;
  color: var(--vp-c-text-2);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Full-viewport 3-pane workspace */
.ce-workspace {
  display: grid;
  grid-template-columns: 240px minmax(0, 1fr) 340px;
  gap: 16px;
  align-items: stretch;
  height: calc(100vh - var(--vp-nav-height, 64px) - 82px);
  min-height: 540px;
}

.ce-workspace.no-yaml {
  grid-template-columns: 240px minmax(0, 1fr);
}

.ce-sidebar {
  overflow-y: auto;
  padding: 12px 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-soft);
}

.ce-group + .ce-group {
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid var(--vp-c-divider);
}

.ce-group-title {
  padding: 0 8px 5px;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--vp-c-text-3);
}

.ce-nav-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  width: 100%;
  padding: 5px 8px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--vp-c-text-1);
  font-size: 13px;
  text-align: left;
  cursor: pointer;
}

.ce-nav-item:hover {
  background: var(--vp-c-default-soft);
}

.ce-nav-item.active {
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-weight: 600;
}

.ce-nav-name {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.ce-nav-count {
  font-size: 11px;
  color: var(--vp-c-text-3);
  flex-shrink: 0;
}

/* Center detail pane */
.ce-detail {
  min-width: 0;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg);
  overflow: hidden;
}

.ce-header {
  padding: 12px 16px;
  border-bottom: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg-soft);
  flex-shrink: 0;
}

.ce-header-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}

.ce-breadcrumb-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.ce-back-btn {
  padding: 2px 8px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 5px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

.ce-back-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.ce-breadcrumbs {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px;
  font-size: 12.5px;
}

.ce-sep {
  color: var(--vp-c-text-3);
}

.ce-crumb {
  border: none;
  background: transparent;
  padding: 1px 4px;
  color: var(--vp-c-text-2);
  cursor: pointer;
  border-radius: 4px;
}

.ce-crumb:hover {
  color: var(--vp-c-brand-1);
}

.ce-crumb.current {
  color: var(--vp-c-text-1);
  font-weight: 600;
}

.ce-source {
  font-size: 12px;
  color: var(--vp-c-text-3);
  white-space: nowrap;
}

.ce-source a {
  color: var(--vp-c-brand-1);
  text-decoration: none;
}

.ce-source a:hover {
  text-decoration: underline;
}

.ce-title-row {
  display: flex;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
}

.ce-title {
  margin: 0;
  font-size: 18px;
  font-weight: 700;
  color: var(--vp-c-text-1);
  white-space: nowrap;
}

.ce-badge {
  font-size: 11.5px;
  font-weight: 600;
  padding: 1px 9px;
  border-radius: 999px;
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  white-space: nowrap;
}

.ce-summary {
  font-size: 13px;
  color: var(--vp-c-text-2);
}

/* Auto-sized single-line-first table */
.ce-table-wrap {
  flex: 1;
  overflow: auto;
}

.ce-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.ce-table th {
  position: sticky;
  top: 0;
  z-index: 2;
  text-align: left;
  padding: 9px 14px;
  font-size: 11.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: var(--vp-c-text-2);
  border-bottom: 1px solid var(--vp-c-divider);
  background: var(--vp-c-bg);
  white-space: nowrap;
}

.ce-th-wide {
  width: 100%;
}

.ce-table td {
  padding: 8px 14px;
  vertical-align: middle;
  border-bottom: 1px solid var(--vp-c-divider);
}

.ce-table tbody tr:last-child td {
  border-bottom: none;
}

.ce-table tbody tr:hover td {
  background: var(--vp-c-bg-soft);
}

.ce-table tr.highlighted td {
  background: var(--vp-c-brand-soft);
}

.ce-col-nowrap {
  white-space: nowrap;
}

.ce-col-type {
  white-space: nowrap;
}

.ce-type-row {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  flex-wrap: nowrap;
}

.ce-field-name {
  font-weight: 600;
  color: var(--vp-c-text-1);
}

.ce-req {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 10.5px;
  font-weight: 600;
  background: var(--vp-c-danger-soft);
  color: var(--vp-c-danger-1);
}

.ce-type {
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.ce-choice {
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--vp-c-default-soft);
  color: var(--vp-c-text-2);
}

.ce-default {
  font-size: 12px;
  color: var(--vp-c-text-2);
}

.ce-muted {
  color: var(--vp-c-text-3);
}

.ce-col-desc {
  width: 100%;
}

.ce-desc-inline {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px 8px;
}

.ce-desc-text {
  font-size: 13px;
  line-height: 1.45;
  color: var(--vp-c-text-2);
}

.ce-chip {
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border: 1px solid var(--vp-c-brand-1);
  border-radius: 999px;
  background: var(--vp-c-brand-soft);
  color: var(--vp-c-brand-1);
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  transition: background 0.15s, color 0.15s;
}

.ce-chip:hover {
  background: var(--vp-c-brand-1);
  color: #ffffff;
}

/* Right YAML pane */
.ce-yaml-pane {
  display: flex;
  flex-direction: column;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  overflow: hidden;
  background: var(--vp-c-bg-soft);
}

.ce-yaml-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 14px;
  font-size: 12px;
  font-weight: 600;
  color: var(--vp-c-text-2);
  border-bottom: 1px solid var(--vp-c-divider);
  flex-shrink: 0;
}

.ce-copy-btn {
  padding: 3px 10px;
  border: 1px solid var(--vp-c-divider);
  border-radius: 5px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}

.ce-copy-btn:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}

.ce-yaml-pre {
  flex: 1;
  margin: 0;
  padding: 12px 14px;
  overflow: auto;
  font-family: var(--vp-font-family-mono);
  font-size: 12px;
  line-height: 1.55;
  color: var(--vp-c-text-1);
}

.ce-yaml-pre code {
  padding: 0;
  background: transparent;
  font-size: inherit;
}

@media (max-width: 1280px) {
  .ce-workspace {
    grid-template-columns: 220px minmax(0, 1fr);
    height: auto;
  }
  .ce-yaml-pane {
    grid-column: 1 / -1;
    max-height: 300px;
  }
}

@media (max-width: 860px) {
  .ce-workspace,
  .ce-workspace.no-yaml {
    grid-template-columns: 1fr;
    height: auto;
  }
  .ce-sidebar {
    max-height: 240px;
  }
  .ce-page-hint {
    display: none;
  }
}
</style>
