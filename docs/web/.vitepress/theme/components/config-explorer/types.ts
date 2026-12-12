export interface ConfigVariant {
  label: string
  nodeId: string
}

export interface ConfigField {
  name: string
  type: string
  required: boolean
  default: unknown
  choices: unknown[]
  description: string
  targetNode: string | null
  variants: ConfigVariant[]
}

export interface ConfigNode {
  id: string
  scope: 'run' | 'draft'
  name: string
  className: string
  category: string
  summary: string
  sourcePath: string
  fields: ConfigField[]
}

export interface ConfigSchemaData {
  version: number
  roots: {
    run: string
    draft: string
  }
  nodes: Record<string, ConfigNode>
}

export interface BreadcrumbItem {
  nodeId: string
  label: string
}

export interface SearchHit {
  nodeId: string
  scope: 'run' | 'draft'
  nodeName: string
  category: string
  fieldName: string
  fieldType: string
  description: string
}

export function formatDefault(value: unknown): string {
  if (value === null) return 'null'
  if (value === undefined) return '—'
  if (typeof value === 'string') return JSON.stringify(value)
  if (typeof value === 'boolean' || typeof value === 'number') return String(value)
  try {
    return JSON.stringify(value)
  } catch {
    return String(value)
  }
}

function yamlScalar(value: unknown, fieldType: string): string {
  if (value === null) return 'null'
  if (typeof value === 'boolean' || typeof value === 'number') return String(value)
  if (typeof value === 'string') {
    if (value === '' || /[:#\n]/.test(value)) return JSON.stringify(value)
    return value
  }
  if (Array.isArray(value)) {
    return value.length === 0 ? '[]' : JSON.stringify(value)
  }
  if (typeof value === 'object') {
    return Object.keys(value as Record<string, unknown>).length === 0
      ? '{}'
      : JSON.stringify(value)
  }
  if (fieldType.includes('int')) return '0'
  if (fieldType.includes('float')) return '0.0'
  if (fieldType.includes('bool')) return 'false'
  return 'null'
}

export function renderYamlSnippet(
  node: ConfigNode,
  nodes: Record<string, ConfigNode>,
  indent = 0,
  depth = 0
): string {
  const pad = '  '.repeat(indent)
  const lines: string[] = []
  for (const field of node.fields) {
    if (field.targetNode && depth < 1 && nodes[field.targetNode]) {
      lines.push(`${pad}${field.name}:`)
      lines.push(renderYamlSnippet(nodes[field.targetNode], nodes, indent + 1, depth + 1))
      continue
    }
    if (field.variants.length > 0) {
      const sample = field.variants.map((v) => v.label).slice(0, 4).join(' | ')
      const more = field.variants.length > 4 ? ' | ...' : ''
      lines.push(`${pad}${field.name}: # ${sample}${more}`)
      continue
    }
    const val = field.required
      ? field.choices.length > 0
        ? yamlScalar(field.choices[0], field.type)
        : `<${field.type}>`
      : yamlScalar(field.default, field.type)
    lines.push(`${pad}${field.name}: ${val}`)
  }
  return lines.join('\n')
}
