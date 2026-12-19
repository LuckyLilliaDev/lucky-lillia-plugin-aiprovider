import { randomUUID } from 'node:crypto'
import type { AiEntry, AiError } from './provider.js'
import type { ChatMessage, ChatOptions, ChatPart, ChatResult, ReasoningEffort, StreamChunk, ToolCall, ToolSpec } from './types.js'

/** OpenAI-specific request body fields that Gemini generateContent rejects with 400 */
const OPENAI_ONLY_FIELDS = new Set([
  'stream_options', 'max_tokens', 'max_completion_tokens', 'reasoning_effort', 'reasoning',
  'n', 'logprobs', 'top_logprobs', 'parallel_tool_calls', 'frequency_penalty', 'presence_penalty',
  'enable_thinking', 'store', 'model', 'messages', 'stream', 'tool_choice',
])

const SKIP_THOUGHT_SIGNATURE = 'skip_thought_signature_validator'

const OFFICIAL_GEMINI_HOST = /^https:\/\/generativelanguage\.googleapis\.com(?::443)?(\/.*)?$/i
const OFFICIAL_GEMINI_PATHS = new Set(['/v1', '/v1beta', '/v1alpha'])
const EXT_MIME: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.bmp': 'image/bmp',
}

function missingId(): string {
  return `call_${randomUUID().replaceAll('-', '')}`
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

/** Matches canonical official Google Gemini native endpoints (excluding the `/openai` compat path). */
export function isOfficialGeminiUrl(baseUrl: string): boolean {
  const match = OFFICIAL_GEMINI_HOST.exec(baseUrl)
  if (!match) return false
  const path = match[1] ?? ''
  return OFFICIAL_GEMINI_PATHS.has(path)
}

export function isGeminiEndpoint(entry: Pick<AiEntry, 'apiType' | 'baseUrl'>): boolean {
  return entry.apiType === 'gemini' || isOfficialGeminiUrl(entry.baseUrl)
}

/** Normalizes a Gemini base URL: strips trailing slashes and pasted `:generateContent` suffixes; defaults bare official host to `/v1beta`. */
export function normalizeGeminiBaseUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '')
    .replace(/\/models\/[^/?#]+:(?:stream)?generateContent(?:\?.*)?$/i, '')
    .replace(/\/+$/, '')
  if (/^https:\/\/generativelanguage\.googleapis\.com(?::443)?$/i.test(trimmed)) {
    return `${trimmed}/v1beta`
  }
  return trimmed
}

export function bareModelName(model: string): string {
  return model.trim().replace(/^models\//, '')
}

export function geminiGeneratePath(model: string, stream: boolean): string {
  const bare = bareModelName(model)
  return `/models/${encodeURIComponent(bare)}:${stream ? 'streamGenerateContent?alt=sse' : 'generateContent'}`
}

export function geminiModelsPath(): string {
  return '/models?pageSize=1000'
}

export function parseGeminiModels(data: unknown): string[] | undefined {
  if (!isPlainObject(data) || !Array.isArray(data.models)) return undefined
  const out: string[] = []
  for (const item of data.models) {
    if (!isPlainObject(item) || typeof item.name !== 'string') return undefined
    const methods = item.supportedGenerationMethods
    if (Array.isArray(methods) && !methods.includes('generateContent')) continue
    const id = bareModelName(item.name)
    if (id) out.push(id)
  }
  return [...new Set(out)]
}

/**
 * Converts standard JSON Schema (including harness `toJsonSchema` output with `additionalProperties: false`,
 * `default`, `Schema.object({})`, etc.) into the OpenAPI 3.0 subset Gemini `FunctionDeclaration.parameters` accepts.
 */
export function sanitizeGeminiSchema(schema: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  let description = typeof schema.description === 'string' ? schema.description : ''

  let rawType = schema.type
  if (Array.isArray(rawType)) {
    const nonNull = rawType.filter(item => item !== 'null')
    if (nonNull.length < rawType.length) out.nullable = true
    rawType = nonNull[0]
  }
  if (typeof rawType === 'string' && ['object', 'string', 'number', 'integer', 'boolean', 'array'].includes(rawType.toLowerCase())) {
    out.type = rawType.toLowerCase()
  }

  if (schema.const !== undefined) {
    if (typeof schema.const === 'string') {
      out.type = 'string'
      out.enum = [schema.const]
    } else if (typeof schema.const === 'number' || typeof schema.const === 'boolean') {
      out.type ??= typeof schema.const === 'boolean' ? 'boolean' : Number.isInteger(schema.const) ? 'integer' : 'number'
      description = description ? `${description} (must be ${String(schema.const)})` : `Must be ${String(schema.const)}`
    }
  } else if (Array.isArray(schema.enum) && schema.enum.length > 0) {
    if (schema.enum.every(item => typeof item === 'string')) {
      out.type = 'string'
      out.enum = schema.enum
    } else {
      const choices = schema.enum.map(item => JSON.stringify(item)).join(', ')
      description = description ? `${description} (allowed values: ${choices})` : `Allowed values: ${choices}`
      if (!out.type) {
        const types = [...new Set(schema.enum.map(item => typeof item))]
        if (types.length === 1 && (types[0] === 'number' || types[0] === 'boolean')) {
          out.type = types[0]
        } else {
          out.type = 'string'
        }
      }
    }
  }

  if (schema.nullable === true) out.nullable = true
  if (typeof schema.format === 'string') out.format = schema.format
  if (typeof schema.pattern === 'string') out.pattern = schema.pattern
  if (typeof schema.minimum === 'number') out.minimum = schema.minimum
  if (typeof schema.maximum === 'number') out.maximum = schema.maximum
  if (typeof schema.minLength === 'number') out.minLength = schema.minLength
  if (typeof schema.maxLength === 'number') out.maxLength = schema.maxLength
  if (typeof schema.minItems === 'number') out.minItems = schema.minItems
  if (typeof schema.maxItems === 'number') out.maxItems = schema.maxItems

  if (isPlainObject(schema.items)) {
    out.items = sanitizeGeminiSchema(schema.items)
  }

  if (isPlainObject(schema.properties)) {
    const props: Record<string, unknown> = {}
    for (const [key, value] of Object.entries(schema.properties)) {
      if (isPlainObject(value)) props[key] = sanitizeGeminiSchema(value)
    }
    if (Object.keys(props).length > 0) {
      out.properties = props
      if (Array.isArray(schema.required)) {
        const validRequired = schema.required.filter((key): key is string => typeof key === 'string' && key in props)
        if (validRequired.length > 0) out.required = validRequired
      }
    }
  }

  if (description) out.description = description
  if (!out.type) out.type = 'object'
  return out
}

function geminiToolDeclaration(tool: ToolSpec): Record<string, unknown> {
  const decl: Record<string, unknown> = { name: tool.name, description: tool.description }
  if (isPlainObject(tool.parameters)) {
    const sanitized = sanitizeGeminiSchema(tool.parameters)
    // Gemini rejects empty `properties: {}` on OBJECT parameters; omit `parameters` for zero-arg tools (e.g. plugin_list).
    if (sanitized.type !== 'object' || isPlainObject(sanitized.properties)) {
      decl.parameters = sanitized
    }
  }
  return decl
}

function parseDataUrl(url: string): { mimeType: string; data: string } | undefined {
  const match = /^data:([^;,]+)?;base64,([\s\S]+)$/i.exec(url)
  if (!match) return undefined
  return { mimeType: (match[1] || 'image/png').trim(), data: match[2].replace(/\s+/g, '') }
}

function mimeFromUrl(url: string): string | undefined {
  try {
    const pathname = new URL(url).pathname.toLowerCase()
    for (const [ext, mime] of Object.entries(EXT_MIME)) {
      if (pathname.endsWith(ext)) return mime
    }
  } catch {}
  return undefined
}

function geminiPartOf(part: ChatPart, sniff: (bytes: Uint8Array) => string | undefined): Record<string, unknown> {
  if (part.type === 'text') return { text: part.text }
  if ('data' in part) {
    const bytes = Buffer.from(part.data instanceof Uint8Array ? part.data : new Uint8Array(part.data))
    return { inlineData: { mimeType: part.mime || sniff(bytes) || 'image/png', data: bytes.toString('base64') } }
  }
  const inline = parseDataUrl(part.url)
  if (inline) return { inlineData: inline }
  const mimeType = mimeFromUrl(part.url)
  return { fileData: { fileUri: part.url, ...mimeType ? { mimeType } : {} } }
}

function textPartsOf(content: string | ChatPart[]): string {
  if (typeof content === 'string') return content
  return content.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('\n')
}

function parseCallArgs(raw: string): Record<string, unknown> {
  const trimmed = raw.trim()
  if (!trimmed) return {}
  try {
    const parsed = JSON.parse(trimmed)
    if (isPlainObject(parsed)) return parsed
    return { value: parsed }
  } catch {
    return { _raw: raw }
  }
}

interface GeminiContent {
  role: 'user' | 'model'
  parts: Record<string, unknown>[]
}

function pushContent(contents: GeminiContent[], role: 'user' | 'model', parts: Record<string, unknown>[]) {
  if (!parts.length) return
  const last = contents.at(-1)
  if (last && last.role === role) {
    last.parts.push(...parts)
  } else {
    contents.push({ role, parts: [...parts] })
  }
}

function isLegacyNoThinkingModel(model: string): boolean {
  return /^gemini-(?:1\.|2\.0)\b/i.test(bareModelName(model))
}

export function geminiContentsOf(
  messages: ChatMessage[],
  model: string,
  sniff: (bytes: Uint8Array) => string | undefined,
): { systemInstruction?: { parts: { text: string }[] }; contents: GeminiContent[] } {
  const systemTexts: string[] = []
  const contents: GeminiContent[] = []
  const callNames = new Map<string, string>()

  let pendingToolParts: Record<string, unknown>[] = []
  let pendingToolImages: Record<string, unknown>[] = []

  const flushTools = () => {
    if (!pendingToolParts.length && !pendingToolImages.length) return
    pushContent(contents, 'user', [...pendingToolParts, ...pendingToolImages])
    pendingToolParts = []
    pendingToolImages = []
  }

  for (const message of messages) {
    if (message.role !== 'tool') flushTools()

    if (message.role === 'system') {
      const text = textPartsOf(message.content).trim()
      if (text) systemTexts.push(text)
    } else if (message.role === 'user') {
      const parts = typeof message.content === 'string'
        ? (message.content ? [{ text: message.content }] : [{ text: '' }])
        : message.content.map(part => geminiPartOf(part, sniff))
      pushContent(contents, 'user', parts)
    } else if (message.role === 'assistant') {
      const parts: Record<string, unknown>[] = []
      const text = textPartsOf(message.content)
      const calls = message.toolCalls?.length ? message.toolCalls : undefined
      if (text) {
        const textPart: Record<string, unknown> = { text }
        if (!calls && message.thoughtSignature) textPart.thoughtSignature = message.thoughtSignature
        parts.push(textPart)
      }
      if (calls) {
        const hasAnySignature = calls.some(call => !!call.thoughtSignature)
        const injectDummy = !hasAnySignature && !isLegacyNoThinkingModel(model)
        calls.forEach((call, index) => {
          callNames.set(call.id, call.name)
          const part: Record<string, unknown> = {
            functionCall: { name: call.name, args: parseCallArgs(call.arguments) },
          }
          if (call.thoughtSignature) {
            part.thoughtSignature = call.thoughtSignature
          } else if (injectDummy && index === 0) {
            part.thoughtSignature = SKIP_THOUGHT_SIGNATURE
          }
          parts.push(part)
        })
      }
      if (parts.length) pushContent(contents, 'model', parts)
    } else if (message.role === 'tool') {
      const fnName = message.name || callNames.get(message.toolCallId) || 'tool'
      const rawParts = typeof message.content === 'string' ? [] : message.content
      const pictures = rawParts.filter((part): part is Extract<ChatPart, { type: 'image' }> => part.type === 'image')
      let text = textPartsOf(message.content)
      if (pictures.length) {
        pendingToolImages.push(
          { text: `Images from tool call ${message.toolCallId}:` },
          ...pictures.map(part => geminiPartOf(part, sniff)),
        )
        text = [text, `[${pictures.length} image(s) attached after the tool results]`].filter(Boolean).join('\n')
      }
      pendingToolParts.push({
        functionResponse: {
          name: fnName,
          response: { result: text },
        },
      })
    }
  }
  flushTools()

  const systemInstruction = systemTexts.length ? { parts: [{ text: systemTexts.join('\n\n') }] } : undefined
  return { systemInstruction, contents }
}

/**
 * Maps `ChatOptions.reasoningEffort` to Gemini's `thinkingConfig`:
 * - Gemini 2.5 uses `thinkingBudget`
 * - Gemini 3 / 4+ use `thinkingLevel` (`thinkingBudget` returns 400 on Gemini 4)
 * - Gemini 1.x / 2.0 omit `thinkingConfig`
 */
export function geminiThinkingConfig(model: string, effort: ReasoningEffort): Record<string, unknown> | undefined {
  const bare = bareModelName(model)
  if (isLegacyNoThinkingModel(bare)) return undefined
  if (/^gemini-2\.5\b/i.test(bare)) {
    const budgets: Record<ReasoningEffort, number> = {
      none: 0,
      low: 1024,
      medium: 8192,
      high: 16384,
      xhigh: 24576,
    }
    return {
      thinkingBudget: budgets[effort],
      ...effort === 'none' ? {} : { includeThoughts: true },
    }
  }
  const isGemini3Flash = /^gemini-3(?:\.\d+)?-flash\b/i.test(bare)
  const supportsXhigh = /^gemini-4-(?:neon|hydrogen)\b/i.test(bare)
  const levels: Record<ReasoningEffort, string> = {
    none: isGemini3Flash ? 'MINIMAL' : 'LOW',
    low: 'LOW',
    medium: 'MEDIUM',
    high: 'HIGH',
    xhigh: supportsXhigh ? 'XHIGH' : 'HIGH',
  }
  return {
    thinkingLevel: levels[effort],
    ...effort === 'none' ? {} : { includeThoughts: true },
  }
}

function stripOpenAiOnly(record: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!record) return {}
  return Object.fromEntries(Object.entries(record).filter(([key]) => !OPENAI_ONLY_FIELDS.has(key)))
}

function mapToolChoice(choice: NonNullable<ChatOptions['toolChoice']>): 'AUTO' | 'NONE' | 'ANY' {
  if (choice === 'none') return 'NONE'
  if (choice === 'required') return 'ANY'
  return 'AUTO'
}

export function geminiRequestBody(
  entry: AiEntry,
  input: string | ChatMessage[],
  options: ChatOptions,
  model: string,
  sniff: (bytes: Uint8Array) => string | undefined,
): Record<string, unknown> {
  const messages: ChatMessage[] = typeof input === 'string' ? [{ role: 'user', content: input }] : input
  const { systemInstruction, contents } = geminiContentsOf(messages, model, sniff)

  const entryExtra = stripOpenAiOnly(entry.body)
  const optionExtra = stripOpenAiOnly(options.body)

  const entryGen = isPlainObject(entryExtra.generationConfig) ? entryExtra.generationConfig : {}
  const optionGen = isPlainObject(optionExtra.generationConfig) ? optionExtra.generationConfig : {}
  const effort = options.reasoningEffort
    ?? (typeof options.body?.reasoning_effort === 'string' ? options.body.reasoning_effort as ReasoningEffort : undefined)
    ?? (typeof entry.body?.reasoning_effort === 'string' ? entry.body.reasoning_effort as ReasoningEffort : undefined)

  const generationConfig: Record<string, unknown> = { ...entryGen }
  if (options.temperature !== undefined) generationConfig.temperature = options.temperature
  if (options.maxTokens !== undefined) generationConfig.maxOutputTokens = options.maxTokens
  if (effort && generationConfig.thinkingConfig === undefined && optionGen.thinkingConfig === undefined) {
    const thinking = geminiThinkingConfig(model, effort)
    if (thinking) generationConfig.thinkingConfig = thinking
  }
  Object.assign(generationConfig, optionGen)

  const body: Record<string, unknown> = {
    ...entryExtra,
    contents,
    ...systemInstruction ? { systemInstruction } : {},
    ...options.tools?.length ? {
      tools: [{ functionDeclarations: options.tools.map(geminiToolDeclaration) }],
      ...options.toolChoice ? { toolConfig: { functionCallingConfig: { mode: mapToolChoice(options.toolChoice) } } } : {},
    } : {},
    ...optionExtra,
  }
  if (Object.keys(generationConfig).length > 0) {
    body.generationConfig = generationConfig
  }
  return body
}

const THINKING_ERROR = /thinking[_ ]?(?:config|level|budget)|include[_ ]?thoughts|does not support thinking/i
const SIGNATURE_ERROR = /unknown name ["']?thought_?signature["']?|cannot find field.*thought_?signature/i
/** Gemini's own answer to a signature it can't verify: "Invalid thought signature." */
export const INVALID_SIGNATURE_ERROR = /(?:invalid|corrupt\w*|mismatch\w*|not valid)\W+thought[_ ]?signature|thought[_ ]?signature\W+(?:is\s+)?(?:invalid|corrupt\w*|mismatch\w*|not valid)/i
const TEMPERATURE_ERROR = /temperature/i

/** Drops or downgrades Gemini fields rejected with HTTP 400 so models with different thinking support still work. */
export function withoutRefusedGemini(body: Record<string, unknown>, error: AiError): Record<string, unknown> | undefined {
  if (error.status !== 400) return undefined
  const gen = isPlainObject(body.generationConfig) ? body.generationConfig : undefined

  if (gen && isPlainObject(gen.thinkingConfig) && THINKING_ERROR.test(error.message)) {
    const tc = gen.thinkingConfig
    const level = typeof tc.thinkingLevel === 'string' ? tc.thinkingLevel.toUpperCase() : undefined
    if (level === 'XHIGH' || level === 'MEDIUM') {
      return { ...body, generationConfig: { ...gen, thinkingConfig: { ...tc, thinkingLevel: 'HIGH' } } }
    }
    if (level === 'MINIMAL') {
      return { ...body, generationConfig: { ...gen, thinkingConfig: { ...tc, thinkingLevel: 'LOW' } } }
    }
    const { thinkingConfig: _removed, ...restGen } = gen
    const next = { ...body }
    if (Object.keys(restGen).length) next.generationConfig = restGen
    else delete next.generationConfig
    return next
  }

  if (INVALID_SIGNATURE_ERROR.test(error.message) && Array.isArray(body.contents)) {
    const contents = withoutSignatures(body.contents)
    if (contents) return { ...body, contents }
  }

  if (SIGNATURE_ERROR.test(error.message) && Array.isArray(body.contents)) {
    let stripped = false
    const contents = body.contents.map(item => {
      if (!isPlainObject(item) || !Array.isArray(item.parts)) return item
      const parts = item.parts.map(part => {
        if (!isPlainObject(part) || !('thoughtSignature' in part)) return part
        stripped = true
        const { thoughtSignature: _removed, ...rest } = part
        return rest
      })
      return { ...item, parts }
    })
    if (stripped) return { ...body, contents }
  }

  if (gen && 'temperature' in gen && TEMPERATURE_ERROR.test(error.message)) {
    const { temperature: _removed, ...restGen } = gen
    const next = { ...body }
    if (Object.keys(restGen).length) next.generationConfig = restGen
    else delete next.generationConfig
    return next
  }

  return undefined
}

/**
 * A thought signature only verifies on the Google project that made it. After a switch of provider, key or model, or
 * behind a relay that spreads requests over several accounts, those in the history are refused as invalid. On function
 * calls, where Gemini 3 wants one, Google's documented dummy takes their place; elsewhere they go. Only those `refused`
 * picks when given, else all. Undefined when nothing is left to replace, so a refusal of the dummies themselves is not
 * retried again.
 */
export function withoutSignatures(contents: unknown[], refused?: (signature: string) => boolean): unknown[] | undefined {
  let changed = false
  const next = contents.map(item => {
    if (!isPlainObject(item) || !Array.isArray(item.parts)) return item
    const parts = item.parts.map(part => {
      if (!isPlainObject(part) || !('thoughtSignature' in part)) return part
      if (part.thoughtSignature === SKIP_THOUGHT_SIGNATURE) return part
      if (refused && !refused(String(part.thoughtSignature))) return part
      if ('functionCall' in part) {
        changed = true
        return { ...part, thoughtSignature: SKIP_THOUGHT_SIGNATURE }
      }
      changed = true
      const { thoughtSignature: _removed, ...rest } = part
      return rest
    })
    return { ...item, parts }
  })
  return changed ? next : undefined
}

/** The real signatures a request carries */
export function signaturesIn(contents: unknown): string[] {
  if (!Array.isArray(contents)) return []
  return contents.flatMap(item => isPlainObject(item) && Array.isArray(item.parts) ? item.parts : [])
    .map(part => isPlainObject(part) ? part.thoughtSignature : undefined)
    .filter((sig): sig is string => typeof sig === 'string' && !!sig && sig !== SKIP_THOUGHT_SIGNATURE)
}

function geminiUsageOf(usage: Record<string, any> | undefined): ChatResult['usage'] {
  if (!usage || typeof usage !== 'object') return undefined
  const input = Number(usage.promptTokenCount) || 0
  const output = (Number(usage.candidatesTokenCount) || 0) + (Number(usage.thoughtsTokenCount) || 0)
  const cacheRead = Number(usage.cachedContentTokenCount) || 0
  return { input, output, ...cacheRead > 0 ? { cacheRead } : {} }
}

function mapFinishReason(raw: unknown, hasToolCalls: boolean): string | undefined {
  if (hasToolCalls) return 'tool_calls'
  if (typeof raw !== 'string' || !raw) return undefined
  switch (raw.toUpperCase()) {
    case 'STOP': return 'stop'
    case 'MAX_TOKENS': return 'length'
    case 'SAFETY':
    case 'RECITATION':
    case 'BLOCKLIST':
    case 'PROHIBITED_CONTENT':
    case 'SPII':
    case 'IMAGE_SAFETY':
      return 'content_filter'
    default:
      return raw.toLowerCase()
  }
}

function signatureOf(part: Record<string, any>): string | undefined {
  const sig = part.thoughtSignature ?? part.thought_signature
  return typeof sig === 'string' && sig ? sig : undefined
}

function extractCandidateParts(parts: unknown): {
  text: string
  reasoning: string
  toolCalls: ToolCall[]
  thoughtSignature?: string
} {
  const texts: string[] = []
  const reasonings: string[] = []
  const toolCalls: ToolCall[] = []
  let thoughtSignature: string | undefined
  if (!Array.isArray(parts)) return { text: '', reasoning: '', toolCalls }
  for (const part of parts) {
    if (!part || typeof part !== 'object') continue
    const sig = signatureOf(part)
    if (part.functionCall && typeof part.functionCall === 'object') {
      const fc = part.functionCall
      const args = fc.args === undefined || fc.args === null ? '{}' : JSON.stringify(fc.args)
      toolCalls.push({
        id: typeof fc.id === 'string' && fc.id ? fc.id : missingId(),
        name: typeof fc.name === 'string' ? fc.name : '',
        arguments: args,
        ...sig ? { thoughtSignature: sig } : {},
      })
    } else if (typeof part.text === 'string') {
      if (part.thought === true) {
        if (part.text) reasonings.push(part.text)
      } else {
        if (part.text) texts.push(part.text)
        if (sig) thoughtSignature = sig
      }
    } else if (sig) {
      thoughtSignature = sig
    }
  }
  return { text: texts.join(''), reasoning: reasonings.join(''), toolCalls, thoughtSignature }
}

export function geminiAnswerOf(
  entry: AiEntry,
  data: Record<string, any> | undefined,
  model: string,
  createError: (message: string) => AiError,
): ChatResult {
  if (!data || typeof data !== 'object') {
    throw createError(`${entry.name} gave no message in its answer`)
  }
  const blockReason = data.promptFeedback?.blockReason
  const candidate = Array.isArray(data.candidates) ? data.candidates[0] : undefined
  if (!candidate) {
    const suffix = blockReason ? ` (blockReason: ${blockReason})` : ''
    throw createError(`${entry.name} gave no candidate in its answer${suffix}`)
  }
  const extracted = extractCandidateParts(candidate.content?.parts)
  if (!extracted.text && !extracted.toolCalls.length && !extracted.reasoning && !Array.isArray(candidate.content?.parts)) {
    const finish = candidate.finishReason ? ` (finishReason: ${candidate.finishReason})` : ''
    throw createError(`${entry.name} gave no message in its answer${finish}`)
  }
  return {
    text: extracted.text,
    ai: entry.name,
    model: typeof data.modelVersion === 'string' && data.modelVersion ? data.modelVersion : bareModelName(model),
    usage: geminiUsageOf(data.usageMetadata),
    finishReason: mapFinishReason(candidate.finishReason, extracted.toolCalls.length > 0),
    ...extracted.reasoning ? { reasoning: extracted.reasoning } : {},
    ...extracted.thoughtSignature ? { thoughtSignature: extracted.thoughtSignature } : {},
    ...extracted.toolCalls.length ? { toolCalls: extracted.toolCalls } : {},
    raw: data,
  }
}

/** Assembles Gemini `:streamGenerateContent?alt=sse` chunks into `StreamChunk` / `ChatResult`. */
export class StreamedGeminiAnswer {
  private text = ''
  private reasoning = ''
  private thoughtSignature?: string
  private readonly calls: ToolCall[] = []
  private readonly rawParts: Record<string, any>[] = []
  private usage?: Record<string, any>
  private rawFinishReason?: string
  private lastChunk?: Record<string, any>

  constructor(private readonly ai: string, private model: string) {
    this.model = bareModelName(model)
  }

  *push(json: Record<string, any>): Generator<StreamChunk> {
    this.lastChunk = json
    if (typeof json.modelVersion === 'string' && json.modelVersion) this.model = json.modelVersion
    if (json.usageMetadata && typeof json.usageMetadata === 'object') this.usage = json.usageMetadata
    const candidate = Array.isArray(json.candidates) ? json.candidates[0] : undefined
    if (!candidate) return
    if (typeof candidate.finishReason === 'string' && candidate.finishReason) {
      this.rawFinishReason = candidate.finishReason
    }
    const parts = candidate.content?.parts
    if (!Array.isArray(parts)) return
    for (const part of parts) {
      if (!part || typeof part !== 'object') continue
      this.rawParts.push(part)
      const sig = signatureOf(part)
      if (part.functionCall && typeof part.functionCall === 'object') {
        const fc = part.functionCall
        const args = fc.args === undefined || fc.args === null ? '{}' : JSON.stringify(fc.args)
        this.calls.push({
          id: typeof fc.id === 'string' && fc.id ? fc.id : missingId(),
          name: typeof fc.name === 'string' ? fc.name : '',
          arguments: args,
          ...sig ? { thoughtSignature: sig } : {},
        })
      } else if (typeof part.text === 'string') {
        if (part.thought === true) {
          if (part.text) {
            this.reasoning += part.text
            yield { type: 'reasoning', text: part.text }
          }
        } else {
          if (part.text) {
            this.text += part.text
            yield { type: 'text', text: part.text }
          }
          if (sig) this.thoughtSignature = sig
        }
      } else if (sig) {
        this.thoughtSignature = sig
      }
    }
  }

  *end(): Generator<StreamChunk> {
    for (const call of this.calls) yield { type: 'tool-call', call }
  }

  result(): ChatResult {
    return {
      text: this.text,
      ai: this.ai,
      model: this.model,
      usage: geminiUsageOf(this.usage),
      finishReason: mapFinishReason(this.rawFinishReason, this.calls.length > 0),
      ...this.reasoning ? { reasoning: this.reasoning } : {},
      ...this.thoughtSignature ? { thoughtSignature: this.thoughtSignature } : {},
      ...this.calls.length ? { toolCalls: this.calls } : {},
      raw: {
        ...this.lastChunk,
        modelVersion: this.model,
        candidates: [{
          content: { role: 'model', parts: this.rawParts },
          ...this.rawFinishReason ? { finishReason: this.rawFinishReason } : {},
        }],
        ...this.usage ? { usageMetadata: this.usage } : {},
      },
    }
  }
}
