import { randomUUID } from 'node:crypto'
import type { AiEntry, AiError } from './provider.js'
import type { ChatMessage, ChatOptions, ChatPart, ChatResult, ReasoningEffort, StreamChunk, ToolCall, ToolSpec } from './types.js'

export const DEFAULT_ANTHROPIC_VERSION = '2023-06-01'
const DEFAULT_MAX_TOKENS = 8192
/** Anthropic enforces a hard cap (5-10 MB) on base64 image payloads; omit anything above 10 MB proactively */
const MAX_ANTHROPIC_BASE64_BYTES = 10 * 1024 * 1024
const ANTHROPIC_IMAGE_MIMES = new Set(['image/jpeg', 'image/png', 'image/gif', 'image/webp'])

/** OpenAI-only request body fields that Anthropic Messages API rejects with HTTP 400 */
const OPENAI_ONLY_FIELDS = new Set([
  'stream_options', 'reasoning_effort', 'reasoning', 'max_completion_tokens',
  'n', 'logprobs', 'top_logprobs', 'parallel_tool_calls', 'frequency_penalty',
  'presence_penalty', 'enable_thinking', 'store',
])

const OFFICIAL_ANTHROPIC_HOST = /^https:\/\/api\.anthropic\.com(?::443)?(\/.*)?$/i

function missingId(): string {
  return `toolu_${randomUUID().replaceAll('-', '')}`
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

/** Matches canonical official Anthropic Messages endpoints (`https://api.anthropic.com/v1`). */
export function isOfficialAnthropicUrl(baseUrl: string): boolean {
  const match = OFFICIAL_ANTHROPIC_HOST.exec(baseUrl)
  if (!match) return false
  return (match[1] ?? '') === '/v1'
}

export function isAnthropicEndpoint(entry: Pick<AiEntry, 'apiType' | 'baseUrl'>): boolean {
  return entry.apiType === 'anthropic' || isOfficialAnthropicUrl(entry.baseUrl)
}

/** Normalizes an Anthropic base URL: strips trailing slashes and `/messages`; defaults bare official host to `/v1`. */
export function normalizeAnthropicBaseUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '').replace(/\/messages(?:\?.*)?$/i, '').replace(/\/+$/, '')
  if (/^https:\/\/api\.anthropic\.com(?::443)?$/i.test(trimmed)) {
    return `${trimmed}/v1`
  }
  return trimmed
}

function parseDataUrl(url: string): { mime: string; data: string } | undefined {
  const match = /^data:([^;,]+);base64,([\s\S]+)$/i.exec(url.trim())
  if (!match) return undefined
  return { mime: match[1].trim().toLowerCase(), data: match[2].replace(/\s+/g, '') }
}

function imageBlockOf(
  part: Extract<ChatPart, { type: 'image' }>,
  sniff: (bytes: Uint8Array) => string | undefined,
): Record<string, unknown> {
  if ('url' in part) {
    const parsed = parseDataUrl(part.url)
    if (parsed) {
      if (parsed.data.length > MAX_ANTHROPIC_BASE64_BYTES) {
        const mb = (parsed.data.length / (1024 * 1024)).toFixed(1)
        return { type: 'text', text: `[图片过大（约 ${mb} MB），超出 Anthropic 接口限制已省略]` }
      }
      if (!ANTHROPIC_IMAGE_MIMES.has(parsed.mime)) {
        return { type: 'text', text: `[不支持的图片格式 ${parsed.mime}，已省略]` }
      }
      return {
        type: 'image',
        source: { type: 'base64', media_type: parsed.mime, data: parsed.data },
      }
    }
    return {
      type: 'image',
      source: { type: 'url', url: part.url },
    }
  }
  const bytes = Buffer.from(part.data instanceof Uint8Array ? part.data : new Uint8Array(part.data))
  const mime = part.mime || sniff(bytes) || 'image/png'
  const data = bytes.toString('base64')
  if (data.length > MAX_ANTHROPIC_BASE64_BYTES) {
    const mb = (data.length / (1024 * 1024)).toFixed(1)
    return { type: 'text', text: `[图片过大（约 ${mb} MB），超出 Anthropic 接口限制已省略]` }
  }
  if (!ANTHROPIC_IMAGE_MIMES.has(mime)) {
    return { type: 'text', text: `[不支持的图片格式 ${mime}，已省略]` }
  }
  return {
    type: 'image',
    source: { type: 'base64', media_type: mime, data },
  }
}

function contentBlocksOf(
  content: string | ChatPart[],
  sniff: (bytes: Uint8Array) => string | undefined,
): Record<string, unknown>[] {
  if (typeof content === 'string') {
    return content ? [{ type: 'text', text: content }] : []
  }
  const blocks: Record<string, unknown>[] = []
  for (const part of content) {
    if (part.type === 'text') {
      if (part.text) blocks.push({ type: 'text', text: part.text })
    } else {
      blocks.push(imageBlockOf(part, sniff))
    }
  }
  return blocks
}

function plainTextOf(content: string | ChatPart[]): string {
  if (typeof content === 'string') return content
  return content.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('\n')
}

function parseToolInput(raw: string): Record<string, unknown> {
  const trimmed = raw.trim()
  if (!trimmed) return {}
  try {
    const parsed = JSON.parse(trimmed)
    return isPlainObject(parsed) ? parsed : { value: parsed }
  } catch {
    return {}
  }
}

function anthropicToolOf(tool: ToolSpec): Record<string, unknown> {
  const schema = isPlainObject(tool.parameters) ? { ...tool.parameters } : {}
  if (schema.type !== 'object') schema.type = 'object'
  if (!isPlainObject(schema.properties)) schema.properties = {}
  return {
    name: tool.name,
    description: tool.description,
    input_schema: schema,
  }
}

function anthropicToolChoiceOf(choice: ChatOptions['toolChoice']): Record<string, unknown> | undefined {
  if (choice === 'auto') return { type: 'auto' }
  if (choice === 'required') return { type: 'any' }
  if (choice === 'none') return { type: 'none' }
  return undefined
}

function thinkingBudgetOf(effort: ReasoningEffort): number | undefined {
  switch (effort) {
    case 'none': return undefined
    case 'low': return 2048
    case 'medium': return 8192
    case 'high': return 16384
    case 'xhigh': return 32768
  }
}

function anthropicEffortOf(effort: ReasoningEffort): string | undefined {
  switch (effort) {
    case 'none': return undefined
    case 'low': return 'low'
    case 'medium': return 'medium'
    case 'high': return 'high'
    case 'xhigh': return 'max'
  }
}

function effortFromBudget(budget: unknown): string {
  if (typeof budget !== 'number') return 'medium'
  if (budget <= 2048) return 'low'
  if (budget <= 8192) return 'medium'
  if (budget <= 16384) return 'high'
  return 'max'
}

/** Claude 4.6+ / 5.x (including Fable) use `thinking: { type: 'adaptive' }` + `output_config.effort` instead of `budget_tokens`. */
function prefersAdaptiveThinking(model: string): boolean {
  return /claude-(?:fable|(?:opus|sonnet|haiku)-(?:4-[6-9]|[5-9](?:[-.]|$)))/i.test(model)
}

function appendTurn(
  out: Array<{ role: 'user' | 'assistant'; content: Record<string, unknown>[] }>,
  role: 'user' | 'assistant',
  blocks: Record<string, unknown>[],
) {
  if (!blocks.length) return
  const prev = out[out.length - 1]
  if (prev && prev.role === role) {
    prev.content.push(...blocks)
  } else {
    out.push({ role, content: [...blocks] })
  }
}

export function anthropicRequestBody(
  entry: AiEntry,
  input: string | ChatMessage[],
  options: ChatOptions,
  model: string,
  sniff: (bytes: Uint8Array) => string | undefined,
): Record<string, unknown> {
  const rawMessages: ChatMessage[] = typeof input === 'string' ? [{ role: 'user', content: input }] : input
  const systemParts: string[] = []
  const turns: Array<{ role: 'user' | 'assistant'; content: Record<string, unknown>[] }> = []

  // Only round-trip signed thinking blocks for assistant tool-call turns after the last user message:
  // earlier completed turns never need thinking blocks and may carry signatures from another model or system prompt.
  let lastUserIdx = -1
  for (let i = rawMessages.length - 1; i >= 0; i--) {
    if (rawMessages[i].role === 'user') {
      lastUserIdx = i
      break
    }
  }

  for (let i = 0; i < rawMessages.length; i++) {
    const msg = rawMessages[i]
    if (msg.role === 'system') {
      const text = plainTextOf(msg.content).trim()
      if (text) systemParts.push(text)
      continue
    }
    if (msg.role === 'user') {
      const blocks = contentBlocksOf(msg.content, sniff)
      appendTurn(turns, 'user', blocks.length ? blocks : [{ type: 'text', text: ' ' }])
      continue
    }
    if (msg.role === 'assistant') {
      const blocks: Record<string, unknown>[] = []
      const inActiveToolLoop = i > lastUserIdx && !!(msg.toolCalls?.length)
      if (inActiveToolLoop && msg.thoughtSignature) {
        blocks.push({ type: 'thinking', thinking: msg.reasoning ?? '', signature: msg.thoughtSignature })
      }
      blocks.push(...contentBlocksOf(msg.content, sniff))
      for (const call of msg.toolCalls ?? []) {
        blocks.push({
          type: 'tool_use',
          id: call.id || missingId(),
          name: call.name,
          input: parseToolInput(call.arguments),
        })
      }
      if (blocks.length) appendTurn(turns, 'assistant', blocks)
      continue
    }
    if (msg.role === 'tool') {
      const resultBlocks = contentBlocksOf(msg.content, sniff)
      const toolContent = typeof msg.content === 'string'
        ? msg.content
        : resultBlocks.length ? resultBlocks : ''
      appendTurn(turns, 'user', [{
        type: 'tool_result',
        tool_use_id: msg.toolCallId,
        content: toolContent,
      }])
    }
  }

  const mergedExtra: Record<string, unknown> = {}
  for (const source of [entry.body, options.body]) {
    if (!source) continue
    for (const [key, value] of Object.entries(source)) {
      if (OPENAI_ONLY_FIELDS.has(key)) continue
      mergedExtra[key] = value
    }
  }

  const body: Record<string, unknown> = {
    ...mergedExtra,
    model,
    messages: turns.length ? turns : [{ role: 'user', content: [{ type: 'text', text: ' ' }] }],
  }

  if (systemParts.length) {
    body.system = [{ type: 'text', text: systemParts.join('\n\n'), cache_control: { type: 'ephemeral' } }]
  }

  if (options.tools?.length) {
    const tools = options.tools.map(anthropicToolOf)
    tools[tools.length - 1] = { ...tools[tools.length - 1], cache_control: { type: 'ephemeral' } }
    body.tools = tools
    const choice = anthropicToolChoiceOf(options.toolChoice)
    if (choice) body.tool_choice = choice
  }

  // Mark the latest non-thinking block in multi-turn conversations so the growing history prefix is cached
  if (turns.length >= 2) {
    const lastTurn = turns[turns.length - 1]
    for (let i = lastTurn.content.length - 1; i >= 0; i--) {
      const block = lastTurn.content[i]
      if (block.type !== 'thinking' && block.type !== 'redacted_thinking') {
        lastTurn.content[i] = { ...block, cache_control: { type: 'ephemeral' } }
        break
      }
    }
  }

  if (options.temperature !== undefined) {
    body.temperature = options.temperature
  }

  if (body.thinking === undefined && options.reasoningEffort !== undefined) {
    if (prefersAdaptiveThinking(model)) {
      const effort = anthropicEffortOf(options.reasoningEffort)
      if (effort !== undefined) {
        body.thinking = { type: 'adaptive' }
        const existingOut = isPlainObject(body.output_config) ? body.output_config : {}
        if (existingOut.effort === undefined) {
          body.output_config = { ...existingOut, effort }
        }
      }
    } else {
      const budget = thinkingBudgetOf(options.reasoningEffort)
      if (budget !== undefined) {
        body.thinking = { type: 'enabled', budget_tokens: budget }
      }
    }
  }

  const explicitMax = options.maxTokens ?? (typeof body.max_tokens === 'number' ? body.max_tokens : undefined)
  let maxTokens = explicitMax ?? DEFAULT_MAX_TOKENS
  if (isPlainObject(body.thinking) && (body.thinking.type === 'enabled' || body.thinking.type === 'adaptive')) {
    const budget = typeof body.thinking.budget_tokens === 'number' ? body.thinking.budget_tokens : 0
    if (budget > 0 && maxTokens <= budget) {
      maxTokens = budget + 4096
    }
    // Anthropic forbids custom temperature (!== 1) when extended/adaptive thinking is enabled
    if (typeof body.temperature === 'number' && body.temperature !== 1) {
      delete body.temperature
    }
  }
  body.max_tokens = maxTokens

  return body
}

const WANTS_ADAPTIVE = /thinking\.type\.adaptive|output_config\.effort/i
const INVALID_THINKING_SIG = /invalid signature|thinking\s*block|bound to a different conversation|block_binding/i
const REFUSED_IMAGE = /image exceeds .* maximum|exceeds .* maximum.*image|could not process image|image.*too large|invalid.*image/i
const REFUSED_THINKING = /thinking|budget_tokens/i
const REFUSED_EFFORT = /output_config|\beffort\b/i
const REFUSED_TEMP = /\b(temperature|top_p)\b/i

function stripImageBlocks(messages: unknown): { messages: unknown[]; removed: boolean } {
  if (!Array.isArray(messages)) return { messages: [], removed: false }
  let removed = false
  const replaceList = (blocks: unknown[]): unknown[] => blocks.map((block) => {
    if (!isPlainObject(block)) return block
    if (block.type === 'image') {
      removed = true
      return { type: 'text', text: '[图片因超出大小或格式限制已省略]' }
    }
    if (block.type === 'tool_result' && Array.isArray(block.content)) {
      return { ...block, content: replaceList(block.content) }
    }
    return block
  })
  const next = messages.map((msg) => {
    if (!isPlainObject(msg) || !Array.isArray(msg.content)) return msg
    return { ...msg, content: replaceList(msg.content) }
  })
  return { messages: next, removed }
}

function stripThinkingBlocks(messages: unknown): { messages: unknown[]; removed: boolean } {
  if (!Array.isArray(messages)) return { messages: [], removed: false }
  let removed = false
  const next = messages.map((msg) => {
    if (!isPlainObject(msg) || !Array.isArray(msg.content)) return msg
    const kept = msg.content.filter((block) => {
      if (isPlainObject(block) && (block.type === 'thinking' || block.type === 'redacted_thinking')) {
        removed = true
        return false
      }
      return true
    })
    if (kept.length === msg.content.length) return msg
    return { ...msg, content: kept.length ? kept : [{ type: 'text', text: ' ' }] }
  })
  return { messages: next, removed }
}

/** Adapts thinking mode (`enabled` -> `adaptive` + `output_config.effort`) or drops refused fields/blocks on HTTP 400. */
export function withoutRefusedAnthropic(
  body: Record<string, unknown>,
  error: AiError,
): Record<string, unknown> | undefined {
  if (error.status !== 400) return undefined
  if (INVALID_THINKING_SIG.test(error.message)) {
    const stripped = stripThinkingBlocks(body.messages)
    if (stripped.removed) {
      return { ...body, messages: stripped.messages }
    }
  }
  if (REFUSED_IMAGE.test(error.message)) {
    const stripped = stripImageBlocks(body.messages)
    if (stripped.removed) {
      return { ...body, messages: stripped.messages }
    }
  }
  if (isPlainObject(body.thinking) && body.thinking.type === 'enabled' && WANTS_ADAPTIVE.test(error.message)) {
    const effort = effortFromBudget(body.thinking.budget_tokens)
    const existingOut = isPlainObject(body.output_config) ? body.output_config : {}
    return {
      ...body,
      thinking: { type: 'adaptive' },
      output_config: { ...existingOut, effort },
    }
  }
  if (isPlainObject(body.output_config) && body.output_config.effort === 'max' && REFUSED_EFFORT.test(error.message)) {
    return { ...body, output_config: { ...body.output_config, effort: 'high' } }
  }
  if ('output_config' in body && REFUSED_EFFORT.test(error.message)) {
    const { output_config: _dropped, ...rest } = body
    return rest
  }
  if ('thinking' in body && REFUSED_THINKING.test(error.message)) {
    const { thinking: _dropped, ...rest } = body
    return rest
  }
  const match = REFUSED_TEMP.exec(error.message)?.[1]
  if (match && match in body) {
    const { [match]: _dropped, ...rest } = body
    return rest
  }
  return undefined
}

function mapStopReason(reason: unknown): string | undefined {
  if (typeof reason !== 'string' || !reason) return undefined
  if (reason === 'end_turn') return 'stop'
  if (reason === 'tool_use') return 'tool_calls'
  if (reason === 'max_tokens') return 'length'
  return reason
}

function usageOf(usage: Record<string, any> | undefined): ChatResult['usage'] {
  if (!usage || typeof usage !== 'object') return undefined
  const cacheWrite = Number(usage.cache_creation_input_tokens) || 0
  const cacheRead = Number(usage.cache_read_input_tokens) || 0
  const input = (Number(usage.input_tokens) || 0) + cacheWrite + cacheRead
  const output = Number(usage.output_tokens) || 0
  return {
    input,
    output,
    ...cacheRead > 0 ? { cacheRead } : {},
    ...cacheWrite > 0 ? { cacheWrite } : {},
  }
}

export function anthropicAnswerOf(
  entry: AiEntry,
  data: Record<string, any> | undefined,
  model: string,
  makeError: (message: string) => AiError,
): ChatResult {
  if (!data || !Array.isArray(data.content)) {
    throw makeError(`${entry.name} gave no content in its Anthropic response`)
  }
  let text = ''
  let reasoning = ''
  let thoughtSignature: string | undefined
  const toolCalls: ToolCall[] = []

  for (const block of data.content) {
    if (!block || typeof block !== 'object') continue
    if (block.type === 'text' && typeof block.text === 'string') {
      text += block.text
    } else if (block.type === 'thinking') {
      if (typeof block.thinking === 'string') reasoning += block.thinking
      if (typeof block.signature === 'string' && block.signature) thoughtSignature = block.signature
    } else if (block.type === 'tool_use') {
      toolCalls.push({
        id: typeof block.id === 'string' && block.id ? block.id : missingId(),
        name: typeof block.name === 'string' ? block.name : '',
        arguments: JSON.stringify(isPlainObject(block.input) ? block.input : (block.input ?? {})),
      })
    }
  }

  return {
    text,
    ai: entry.name,
    model: typeof data.model === 'string' && data.model ? data.model : model,
    usage: usageOf(data.usage),
    finishReason: mapStopReason(data.stop_reason),
    ...reasoning ? { reasoning } : {},
    ...thoughtSignature ? { thoughtSignature } : {},
    ...toolCalls.length ? { toolCalls } : {},
    raw: data,
  }
}

interface PendingAnthropicCall {
  index: number
  id: string
  name: string
  arguments: string
}

/** Collects Anthropic Messages SSE events into StreamChunk yields and a final ChatResult. */
export class StreamedAnthropicAnswer {
  private id = ''
  private text = ''
  private reasoning = ''
  private thoughtSignature = ''
  private readonly pending = new Map<number, PendingAnthropicCall>()
  private finalizedCalls?: ToolCall[]
  private inputTokens = 0
  private outputTokens = 0
  private cacheReadTokens = 0
  private cacheWriteTokens = 0
  private hasUsage = false
  private stopReason?: string

  constructor(private readonly ai: string, private model: string) {}

  *push(event: Record<string, any>): Generator<StreamChunk> {
    const type = event.type
    if (type === 'message_start') {
      const msg = event.message
      if (msg && typeof msg === 'object') {
        if (typeof msg.id === 'string') this.id = msg.id
        if (typeof msg.model === 'string' && msg.model) this.model = msg.model
        const u = usageOf(msg.usage)
        if (u) {
          this.hasUsage = true
          this.inputTokens = u.input
          this.outputTokens = Math.max(this.outputTokens, u.output)
          if (u.cacheRead) this.cacheReadTokens = u.cacheRead
          if (u.cacheWrite) this.cacheWriteTokens = u.cacheWrite
        }
      }
      return
    }

    if (type === 'content_block_start') {
      const index = typeof event.index === 'number' ? event.index : this.pending.size
      const block = event.content_block
      if (!block || typeof block !== 'object') return
      if (block.type === 'text' && typeof block.text === 'string' && block.text) {
        this.text += block.text
        yield { type: 'text', text: block.text }
      } else if (block.type === 'thinking') {
        if (typeof block.thinking === 'string' && block.thinking) {
          this.reasoning += block.thinking
          yield { type: 'reasoning', text: block.thinking }
        }
        if (typeof block.signature === 'string' && block.signature) {
          this.thoughtSignature += block.signature
        }
      } else if (block.type === 'tool_use') {
        const initialInput = isPlainObject(block.input) && Object.keys(block.input).length > 0
          ? JSON.stringify(block.input)
          : ''
        this.pending.set(index, {
          index,
          id: typeof block.id === 'string' && block.id ? block.id : missingId(),
          name: typeof block.name === 'string' ? block.name : '',
          arguments: initialInput,
        })
      }
      return
    }

    if (type === 'content_block_delta') {
      const delta = event.delta
      if (!delta || typeof delta !== 'object') return
      if (delta.type === 'text_delta' && typeof delta.text === 'string' && delta.text) {
        this.text += delta.text
        yield { type: 'text', text: delta.text }
      } else if (delta.type === 'thinking_delta' && typeof delta.thinking === 'string' && delta.thinking) {
        this.reasoning += delta.thinking
        yield { type: 'reasoning', text: delta.thinking }
      } else if (delta.type === 'signature_delta' && typeof delta.signature === 'string' && delta.signature) {
        this.thoughtSignature += delta.signature
      } else if (delta.type === 'input_json_delta' && typeof delta.partial_json === 'string') {
        const index = typeof event.index === 'number' ? event.index : undefined
        const target = index !== undefined
          ? this.pending.get(index)
          : [...this.pending.values()].at(-1)
        if (target) target.arguments += delta.partial_json
      }
      return
    }

    if (type === 'message_delta') {
      if (event.delta && typeof event.delta === 'object' && typeof event.delta.stop_reason === 'string') {
        this.stopReason = event.delta.stop_reason
      }
      if (event.usage && typeof event.usage === 'object') {
        this.hasUsage = true
        if (typeof event.usage.cache_read_input_tokens === 'number') {
          this.cacheReadTokens = event.usage.cache_read_input_tokens
        }
        if (typeof event.usage.cache_creation_input_tokens === 'number') {
          this.cacheWriteTokens = event.usage.cache_creation_input_tokens
        }
        if (typeof event.usage.input_tokens === 'number') {
          this.inputTokens = (Number(event.usage.input_tokens) || 0)
            + (Number(event.usage.cache_creation_input_tokens) || this.cacheWriteTokens)
            + (Number(event.usage.cache_read_input_tokens) || this.cacheReadTokens)
        }
        if (typeof event.usage.output_tokens === 'number') {
          this.outputTokens = event.usage.output_tokens
        }
      }
    }
  }

  *end(): Generator<StreamChunk> {
    for (const call of this.toolCalls()) yield { type: 'tool-call', call }
  }

  private toolCalls(): ToolCall[] {
    this.finalizedCalls ??= [...this.pending.values()]
      .sort((a, b) => a.index - b.index)
      .map(call => ({
        id: call.id || missingId(),
        name: call.name,
        arguments: call.arguments.trim() || '{}',
      }))
    return this.finalizedCalls
  }

  result(): ChatResult {
    const toolCalls = this.toolCalls()
    const content: Record<string, unknown>[] = []
    if (this.reasoning || this.thoughtSignature) {
      content.push({
        type: 'thinking',
        thinking: this.reasoning,
        ...this.thoughtSignature ? { signature: this.thoughtSignature } : {},
      })
    }
    if (this.text) content.push({ type: 'text', text: this.text })
    for (const call of toolCalls) {
      content.push({ type: 'tool_use', id: call.id, name: call.name, input: parseToolInput(call.arguments) })
    }
    const usage = this.hasUsage
      ? {
          input: this.inputTokens,
          output: this.outputTokens,
          ...this.cacheReadTokens > 0 ? { cacheRead: this.cacheReadTokens } : {},
          ...this.cacheWriteTokens > 0 ? { cacheWrite: this.cacheWriteTokens } : {},
        }
      : undefined
    return {
      text: this.text,
      ai: this.ai,
      model: this.model,
      usage,
      finishReason: mapStopReason(this.stopReason),
      ...this.reasoning ? { reasoning: this.reasoning } : {},
      ...this.thoughtSignature ? { thoughtSignature: this.thoughtSignature } : {},
      ...toolCalls.length ? { toolCalls } : {},
      raw: {
        id: this.id,
        type: 'message',
        role: 'assistant',
        model: this.model,
        content,
        stop_reason: this.stopReason ?? null,
        ...usage ? { usage: { input_tokens: usage.input, output_tokens: usage.output } } : {},
      },
    }
  }
}
