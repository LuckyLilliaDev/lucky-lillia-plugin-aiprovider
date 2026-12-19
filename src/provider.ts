import { randomUUID } from 'node:crypto'
import { Context, Service } from '@luckylillia-dev/plugin-sdk'
import {
  anthropicAnswerOf, anthropicRequestBody, DEFAULT_ANTHROPIC_VERSION, isAnthropicEndpoint,
  isOfficialAnthropicUrl, StreamedAnthropicAnswer, withoutRefusedAnthropic,
} from './anthropic.js'
import {
  geminiAnswerOf, geminiGeneratePath, geminiModelsPath, geminiRequestBody, isGeminiEndpoint,
  INVALID_SIGNATURE_ERROR, isOfficialGeminiUrl, parseGeminiModels, signaturesIn, StreamedGeminiAnswer, withoutRefusedGemini, withoutSignatures,
} from './gemini.js'
import { responsesAnswerOf, responsesRequestBody, StreamedResponseAnswer } from './responses.js'
import type {
  AiError as AiErrorShape, AiErrorKind, AiProvider as AiProviderApi, AiInfo, ApiType, ChatMessage, ChatOptions, ChatPart, ChatResult,
  StreamChunk, ToolCall, ToolSpec,
} from './types.js'

/** When assistant messages carry their `reasoning` back as `reasoning_content`; see sendsReasoning() */
export type ReasoningPassback = 'auto' | 'tools' | 'never'

export interface AiEntry {
  name: string
  /** Protocol format; defaults to `'openai'` (official Gemini URLs auto-detect as `'gemini'`) */
  apiType?: ApiType
  /** Up to the version, without a trailing slash: `https://api.openai.com/v1` or `https://generativelanguage.googleapis.com/v1beta` */
  baseUrl: string
  apiKey: string
  models: string[]
  proxy: boolean
  timeout: number
  headers: Record<string, string>
  body: Record<string, unknown>
  /** Takes tool calls, as `AiInfo.tools` tells; true when left out */
  tools?: boolean
  /** `auto` when left out */
  sendReasoning?: ReasoningPassback
}

export interface ProviderSettings {
  ais: AiEntry[]
  /** Name of the default AI; the first one when it names none */
  default: string
}

/** Held by the entry, which puts new settings in */
export interface ProviderState {
  current: ProviderSettings
}

export interface AiStats {
  calls: number
  failures: number
  /** Milliseconds until the answer began, last time */
  latency?: number
  lastError?: { at: number; message: string }
}

interface ErrorDetails {
  ai?: string
  status?: number
  code?: string
  /** The request field the provider refused (OpenAI's `error.param`) */
  param?: string
}

export class AiError extends Error implements AiErrorShape {
  readonly name = 'AiError' as const
  readonly ai?: string
  readonly status?: number
  readonly code?: string
  readonly param?: string

  constructor(message: string, readonly kind: AiErrorKind, details: ErrorDetails = {}) {
    super(message)
    this.ai = details.ai
    this.status = details.status
    this.code = details.code
    this.param = details.param
  }
}

const CHAT = '/chat/completions'
const RESPONSES = '/responses'
const ANTHROPIC_MESSAGES = '/messages'
/** Models that reject /chat/completions and direct callers to /v1/responses */
const NEEDS_RESPONSES = /\/?v1\/responses\b|use the responses api|only supported in .*responses/i
/** Fallback when an endpoint has no /responses route but accepts reasoning_effort='none' on /chat/completions */
const ACCEPTS_REASONING_NONE = /set reasoning_effort to ['"]?none['"]?/i

/**
 * `ctx.ai`. The settings come in a holder its entry updates in place, so a change of them reaches the plugins using
 * the provider without restarting them. Called through ctx it runs on a shadow: mutate fields, never reassign them.
 */
/** Per AI, the most refused thought signatures remembered */
const REFUSED_SIGNATURES_KEPT = 2000

export class AiProviderService extends Service implements AiProviderApi {
  static inject = ['http']

  readonly stats = new Map<string, AiStats>()
  /** `${baseUrl}\0${model}` pairs known to require /responses */
  private readonly responsesModels = new Set<string>()
  /**
   * By AI name, the thought signatures it refused as invalid. The history harness keeps still has them, so without
   * this every later request of the session would be refused once first.
   */
  private readonly refusedSignatures = new Map<string, Set<string>>()

  constructor(ctx: Context, private readonly settings: ProviderState) {
    super(ctx, 'ai')
  }

  list(): AiInfo[] {
    return this.settings.current.ais.map(info)
  }

  get(name?: string): AiInfo | undefined {
    const entry = this.find(name)
    return entry && info(entry)
  }

  /** The name the default AI goes by, if there is one */
  defaultName(): string | undefined {
    return this.find()?.name
  }

  async chat(input: string | ChatMessage[], options: ChatOptions = {}): Promise<ChatResult> {
    return this.chatEntry(this.require(options.ai), input, options)
  }

  private async chatEntry(entry: AiEntry, input: string | ChatMessage[], options: ChatOptions, recordStats = true): Promise<ChatResult> {
    const task = async () => {
      const model = requireModel(entry, options)
      const key = `${entry.baseUrl}\0${model}`
      const signal = withSignal(AbortSignal.timeout(options.timeout ?? entry.timeout), options.signal)
      if (isGeminiEndpoint(entry)) {
        return this.chatViaGemini(entry, input, options, model, signal, recordStats)
      }
      if (isAnthropicEndpoint(entry)) {
        return this.chatViaAnthropic(entry, input, options, model, signal, recordStats)
      }
      if (this.responsesModels.has(key)) {
        return this.chatViaResponses(entry, input, options, model, signal, recordStats)
      }
      const body = requestBody(entry, input, options)
      try {
        const response = await this.complete(entry, CHAT, body, signal, options.signal, recordStats)
        return answerOf(entry, await readJson(response, entry, options.signal), String(body.model))
      } catch (e) {
        if (!(e instanceof AiError) || !wantsResponses(e)) throw e
        try {
          const result = await this.chatViaResponses(entry, input, options, model, signal, recordStats)
          this.responsesModels.add(key)
          return result
        } catch (fallbackError) {
          if (fallbackError instanceof AiError && fallbackError.status === 404 && ACCEPTS_REASONING_NONE.test(e.message) && body.reasoning_effort !== 'none') {
            const response = await this.complete(entry, CHAT, { ...body, reasoning_effort: 'none' }, signal, options.signal, recordStats)
            return answerOf(entry, await readJson(response, entry, options.signal), String(body.model))
          }
          throw fallbackError
        }
      }
    }
    return recordStats ? this.track(entry, options.signal, task) : task()
  }

  private async chatViaResponses(
    entry: AiEntry, input: string | ChatMessage[], options: ChatOptions, model: string, signal: AbortSignal, recordStats: boolean,
  ): Promise<ChatResult> {
    const body = responsesRequestBody(entry, input, options, dataUrl)
    const response = await this.complete(entry, RESPONSES, body, signal, options.signal, recordStats)
    const result = responsesAnswerOf(entry, await readJson(response, entry, options.signal), model)
    if (!result) throw new AiError(`${entry.name} gave no output in its response`, 'response', { ai: entry.name })
    return result
  }

  private async chatViaGemini(
    entry: AiEntry, input: string | ChatMessage[], options: ChatOptions, model: string, signal: AbortSignal, recordStats: boolean,
  ): Promise<ChatResult> {
    const body = this.geminiBody(entry, input, options, model)
    const response = await this.complete(entry, geminiGeneratePath(model, false), body, signal, options.signal, recordStats, this.geminiAdjust(entry))
    return geminiAnswerOf(entry, await readJson(response, entry, options.signal), model, msg => new AiError(msg, 'response', { ai: entry.name }))
  }

  private async chatViaAnthropic(
    entry: AiEntry, input: string | ChatMessage[], options: ChatOptions, model: string, signal: AbortSignal, recordStats: boolean,
  ): Promise<ChatResult> {
    const body = anthropicRequestBody(entry, input, options, model, sniff)
    const response = await this.complete(entry, ANTHROPIC_MESSAGES, body, signal, options.signal, recordStats, withoutRefusedAnthropic)
    return anthropicAnswerOf(entry, await readJson(response, entry, options.signal), model, msg => new AiError(msg, 'response', { ai: entry.name }))
  }

  /** Settings-page calls use a detached entry and never replace configuration or affect live call statistics. */
  async test(draft: AiEntry, source?: string, model?: string): Promise<ChatResult> {
    return this.chatEntry(this.draftEntry(draft, source), '只回复两个字母：OK', { model }, false)
  }

  async models(draft: AiEntry, source?: string): Promise<string[]> {
    const entry = this.draftEntry(draft, source)
    if (isGeminiEndpoint(entry)) {
      const response = await this.call(entry, geminiModelsPath(), { method: 'GET', signal: AbortSignal.timeout(entry.timeout) }, undefined, false)
      const data = await readJson(response, entry)
      const models = parseGeminiModels(data)
      if (!models) {
        throw new AiError(`${entry.name} 返回的模型列表格式不正确，应为 models[].name`, 'response', { ai: entry.name })
      }
      return models
    }
    const response = await this.call(entry, '/models', { method: 'GET', signal: AbortSignal.timeout(entry.timeout) }, undefined, false)
    const data = await readJson(response, entry)
    if (!Array.isArray(data?.data) || data.data.some((item: unknown) => !item || typeof item !== 'object' || typeof (item as { id?: unknown }).id !== 'string')) {
      throw new AiError(`${entry.name} 返回的模型列表格式不正确，应为 data[].id`, 'response', { ai: entry.name })
    }
    return [...new Set<string>(data.data.map((item: { id: string }) => item.id.trim()).filter(Boolean))]
  }

  private draftEntry(draft: AiEntry, source?: string): AiEntry {
    if (!/^\*{8}(?:#.*)?$/.test(draft.apiKey)) return draft
    const saved = source?.trim() ? this.find(source.trim()) : undefined
    if (!saved) throw new AiError('无法找到这条接口原来保存的 API Key，请重新输入', 'config', { ai: draft.name })
    // A rename is harmless, but a changed destination must never receive a hidden credential implicitly.
    if (originOf(saved.baseUrl) !== originOf(draft.baseUrl)) {
      throw new AiError('接口地址的协议、域名或端口已改变，请重新输入 API Key 后再测试或获取模型', 'config', { ai: draft.name })
    }
    return { ...draft, apiKey: saved.apiKey }
  }

  async *stream(input: string | ChatMessage[], options: ChatOptions = {}): AsyncIterable<string> {
    for await (const chunk of this.streamChat(input, options)) {
      if (chunk.type === 'text') yield chunk.text
    }
  }

  async *streamChat(input: string | ChatMessage[], options: ChatOptions = {}): AsyncIterable<StreamChunk> {
    const entry = this.require(options.ai)
    this.statsOf(entry.name).calls++
    // A long answer takes minutes: the timeout is for the wait between pieces
    const idle = new IdleTimeout(options.timeout ?? entry.timeout)
    try {
      const model = requireModel(entry, options)
      const key = `${entry.baseUrl}\0${model}`
      const signal = withSignal(idle.signal, options.signal)
      if (isGeminiEndpoint(entry)) {
        yield* this.streamViaGemini(entry, input, options, model, idle, signal)
        return
      }
      if (isAnthropicEndpoint(entry)) {
        yield* this.streamViaAnthropic(entry, input, options, model, idle, signal)
        return
      }
      if (this.responsesModels.has(key)) {
        yield* this.streamViaResponses(entry, input, options, model, idle, signal)
        return
      }
      const body: Record<string, unknown> = { ...requestBody(entry, input, options), stream: true }
      let response: Response
      try {
        response = await this.complete(entry, CHAT, body, signal, options.signal)
      } catch (e) {
        if (!(e instanceof AiError) || !wantsResponses(e)) throw e
        try {
          yield* this.streamViaResponses(entry, input, options, model, idle, signal, () => this.responsesModels.add(key))
          return
        } catch (fallbackError) {
          if (fallbackError instanceof AiError && fallbackError.status === 404 && ACCEPTS_REASONING_NONE.test(e.message) && body.reasoning_effort !== 'none') {
            response = await this.complete(entry, CHAT, { ...body, reasoning_effort: 'none' }, signal, options.signal)
          } else {
            throw fallbackError
          }
        }
      }
      // Some providers ignore `stream` and answer at once
      if (response.headers.get('content-type')?.includes('application/json')) {
        const result = answerOf(entry, await readJson(response, entry, options.signal), String(body.model))
        if (result.reasoning) yield { type: 'reasoning', text: result.reasoning }
        if (result.text) yield { type: 'text', text: result.text }
        for (const call of result.toolCalls ?? []) yield { type: 'tool-call', call }
        yield { type: 'done', result }
        return
      }
      if (!response.body) throw new AiError(`${entry.name} answered without a body`, 'response', { ai: entry.name })
      const answer = new StreamedAnswer(entry.name, String(body.model))
      try {
        for await (const json of events(response.body, idle)) {
          if (json.error) throw new AiError(`${entry.name}: ${errorMessage(json)}`, 'response', { ai: entry.name, code: codeOf(json.error) })
          yield* answer.push(json)
        }
      } catch (e) {
        throw e instanceof AiError ? e : transportError(e, entry, options.signal)
      }
      yield* answer.end()
      yield { type: 'done', result: answer.result() }
    } catch (e) {
      this.failed(entry, e, options.signal)
      throw e
    } finally {
      idle.clear()
    }
  }

  private async *streamViaResponses(
    entry: AiEntry,
    input: string | ChatMessage[],
    options: ChatOptions,
    model: string,
    idle: IdleTimeout,
    signal: AbortSignal,
    onConnected?: () => void,
  ): AsyncGenerator<StreamChunk> {
    const body: Record<string, unknown> = { ...responsesRequestBody(entry, input, options, dataUrl), stream: true }
    const response = await this.complete(entry, RESPONSES, body, signal, options.signal)
    onConnected?.()
    if (response.headers.get('content-type')?.includes('application/json')) {
      const result = responsesAnswerOf(entry, await readJson(response, entry, options.signal), model)
      if (!result) throw new AiError(`${entry.name} gave no output in its response`, 'response', { ai: entry.name })
      if (result.reasoning) yield { type: 'reasoning', text: result.reasoning }
      if (result.text) yield { type: 'text', text: result.text }
      for (const call of result.toolCalls ?? []) yield { type: 'tool-call', call }
      yield { type: 'done', result }
      return
    }
    if (!response.body) throw new AiError(`${entry.name} answered without a body`, 'response', { ai: entry.name })
    const answer = new StreamedResponseAnswer(entry.name, model)
    try {
      for await (const json of events(response.body, idle)) {
        if (json.error) throw new AiError(`${entry.name}: ${errorMessage(json)}`, 'response', { ai: entry.name, code: codeOf(json.error) })
        if (json.type === 'response.failed') {
          const err = json.response?.error
          throw new AiError(`${entry.name}: ${errorMessage(err ?? json)}`, 'response', { ai: entry.name, code: codeOf(err) })
        }
        yield* answer.push(json)
      }
    } catch (e) {
      throw e instanceof AiError ? e : transportError(e, entry, options.signal)
    }
    yield* answer.end()
    yield { type: 'done', result: answer.result() }
  }

  private async *streamViaGemini(
    entry: AiEntry,
    input: string | ChatMessage[],
    options: ChatOptions,
    model: string,
    idle: IdleTimeout,
    signal: AbortSignal,
  ): AsyncGenerator<StreamChunk> {
    const body = this.geminiBody(entry, input, options, model)
    const response = await this.complete(entry, geminiGeneratePath(model, true), body, signal, options.signal, true, this.geminiAdjust(entry))
    if (response.headers.get('content-type')?.includes('application/json')) {
      const result = geminiAnswerOf(entry, await readJson(response, entry, options.signal), model, msg => new AiError(msg, 'response', { ai: entry.name }))
      if (result.reasoning) yield { type: 'reasoning', text: result.reasoning }
      if (result.text) yield { type: 'text', text: result.text }
      for (const call of result.toolCalls ?? []) yield { type: 'tool-call', call }
      yield { type: 'done', result }
      return
    }
    if (!response.body) throw new AiError(`${entry.name} answered without a body`, 'response', { ai: entry.name })
    const answer = new StreamedGeminiAnswer(entry.name, model)
    try {
      for await (const raw of events(response.body, idle)) {
        const json = Array.isArray(raw) ? raw[0] : raw
        if (!json || typeof json !== 'object') continue
        if (json.error) throw new AiError(`${entry.name}: ${errorMessage(json)}`, 'response', { ai: entry.name, code: codeOf(json.error) })
        if (json.promptFeedback?.blockReason && !json.candidates?.length) {
          throw new AiError(`${entry.name} blocked the request (blockReason: ${json.promptFeedback.blockReason})`, 'response', { ai: entry.name })
        }
        yield* answer.push(json)
      }
    } catch (e) {
      throw e instanceof AiError ? e : transportError(e, entry, options.signal)
    }
    yield* answer.end()
    yield { type: 'done', result: answer.result() }
  }

  private async *streamViaAnthropic(
    entry: AiEntry,
    input: string | ChatMessage[],
    options: ChatOptions,
    model: string,
    idle: IdleTimeout,
    signal: AbortSignal,
  ): AsyncGenerator<StreamChunk> {
    const body: Record<string, unknown> = { ...anthropicRequestBody(entry, input, options, model, sniff), stream: true }
    const response = await this.complete(entry, ANTHROPIC_MESSAGES, body, signal, options.signal, true, withoutRefusedAnthropic)
    if (response.headers.get('content-type')?.includes('application/json')) {
      const result = anthropicAnswerOf(entry, await readJson(response, entry, options.signal), model, msg => new AiError(msg, 'response', { ai: entry.name }))
      if (result.reasoning) yield { type: 'reasoning', text: result.reasoning }
      if (result.text) yield { type: 'text', text: result.text }
      for (const call of result.toolCalls ?? []) yield { type: 'tool-call', call }
      yield { type: 'done', result }
      return
    }
    if (!response.body) throw new AiError(`${entry.name} answered without a body`, 'response', { ai: entry.name })
    const answer = new StreamedAnthropicAnswer(entry.name, model)
    try {
      for await (const json of events(response.body, idle)) {
        if (json.type === 'error' || json.error) {
          throw new AiError(`${entry.name}: ${errorMessage(json)}`, 'response', { ai: entry.name, code: codeOf(json.error ?? json) })
        }
        yield* answer.push(json)
      }
    } catch (e) {
      throw e instanceof AiError ? e : transportError(e, entry, options.signal)
    }
    yield* answer.end()
    yield { type: 'done', result: answer.result() }
  }

  async request(ai: string | undefined, path: string, init: RequestInit & { timeout?: number } = {}): Promise<Response> {
    const entry = this.require(ai)
    const { timeout, ...rest } = init
    const caller = rest.signal ?? undefined
    return this.track(entry, caller, () => {
      const signal = withSignal(AbortSignal.timeout(timeout ?? entry.timeout), caller)
      return this.call(entry, path.startsWith('/') ? path : `/${path}`, { ...rest, signal }, caller)
    })
  }

  private find(name?: string): AiEntry | undefined {
    const { ais, default: preferred } = this.settings.current
    if (name) return ais.find(entry => entry.name === name)
    return ais.find(entry => entry.name === preferred) ?? ais[0]
  }

  private require(name?: string): AiEntry {
    const entry = this.find(name)
    if (entry) return entry
    throw new AiError(name ? `no AI service named ${name}` : 'no AI service is set up', 'config', { ai: name || undefined })
  }

  private statsOf(name: string): AiStats {
    let stats = this.stats.get(name)
    if (!stats) this.stats.set(name, stats = { calls: 0, failures: 0 })
    return stats
  }

  private async track<T>(entry: AiEntry, callerSignal: AbortSignal | undefined, task: () => Promise<T>): Promise<T> {
    this.statsOf(entry.name).calls++
    try {
      return await task()
    } catch (e) {
      this.failed(entry, e, callerSignal)
      throw e
    }
  }

  /** The caller's own abort is no failure of the AI */
  private failed(entry: AiEntry, error: unknown, callerSignal?: AbortSignal) {
    if (callerSignal?.aborted) return
    const stats = this.statsOf(entry.name)
    stats.failures++
    stats.lastError = { at: Date.now(), message: error instanceof Error ? error.message : String(error) }
  }

  /**
   * The chat completion, sent again when another try may go through: without a field the model refuses (OpenAI's
   * reasoning models take no temperature and want max_completion_tokens), and once after a 5xx or a dropped
   * connection. A timeout is not tried again: that would double the wait.
   */
  /** Signatures this AI refused before go at once, instead of after another refusal */
  private geminiBody(entry: AiEntry, input: string | ChatMessage[], options: ChatOptions, model: string): Record<string, unknown> {
    const body = geminiRequestBody(entry, input, options, model, sniff)
    const refused = this.refusedSignatures.get(entry.name)
    if (!refused?.size || !Array.isArray(body.contents)) return body
    const contents = withoutSignatures(body.contents, sig => refused.has(sig))
    return contents ? { ...body, contents } : body
  }

  private geminiAdjust(entry: AiEntry) {
    return (body: Record<string, unknown>, error: AiError) => {
      const next = withoutRefusedGemini(body, error)
      if (next && INVALID_SIGNATURE_ERROR.test(error.message)) {
        // Which one failed is not said: all of them went in the retry, all are remembered
        const refused = this.refusedSignatures.get(entry.name) ?? new Set<string>()
        for (const sig of signaturesIn(body.contents)) {
          refused.delete(sig)
          refused.add(sig)
        }
        // Oldest first: a long session keeps adding
        for (const sig of refused) {
          if (refused.size <= REFUSED_SIGNATURES_KEPT) break
          refused.delete(sig)
        }
        this.refusedSignatures.set(entry.name, refused)
      }
      return next
    }
  }

  private async complete(
    entry: AiEntry,
    path: string,
    body: Record<string, unknown>,
    signal: AbortSignal,
    callerSignal?: AbortSignal,
    recordStats = true,
    adjust: (body: Record<string, unknown>, error: AiError) => Record<string, unknown> | undefined = withoutRefused,
  ): Promise<Response> {
    let adjusted = 0
    let retried = false
    for (;;) {
      try {
        return await this.call(entry, path, { ...post(body), signal }, callerSignal, recordStats)
      } catch (e) {
        if (!(e instanceof AiError)) throw e
        const next = adjusted < 3 ? adjust(body, e) : undefined
        if (next) {
          body = next
          adjusted++
          continue
        }
        if (retried || !transient(e)) throw e
        retried = true
        try {
          await pause(1000, signal)
        } catch (reason) {
          throw transportError(reason, entry, callerSignal)
        }
      }
    }
  }

  private async call(entry: AiEntry, path: string, init: RequestInit, callerSignal?: AbortSignal, recordStats = true): Promise<Response> {
    // `api.openai.com/v1`, the usual slip, does not parse as an address at all
    if (!/^https?:\/\//i.test(entry.baseUrl)) {
      throw new AiError(`the address of ${entry.name} should start with http:// or https://: ${entry.baseUrl}`, 'config', { ai: entry.name })
    }
    const started = Date.now()
    const headers = new Headers(init.headers)
    for (const [key, value] of Object.entries(entry.headers)) headers.set(key, value)
    if (isGeminiEndpoint(entry)) {
      // Google's native Gemini API rejects `Authorization: Bearer <API key>` (expects OAuth2) and uses `x-goog-api-key`
      if (entry.apiKey && !headers.has('x-goog-api-key') && !headers.has('authorization')) {
        headers.set('x-goog-api-key', entry.apiKey)
      }
    } else if (isAnthropicEndpoint(entry)) {
      if (entry.apiKey && !headers.has('x-api-key') && !headers.has('authorization')) {
        headers.set('x-api-key', entry.apiKey)
      }
      if (!headers.has('anthropic-version')) {
        headers.set('anthropic-version', DEFAULT_ANTHROPIC_VERSION)
      }
    } else {
      // Some providers take the key in a header of their own (Azure's api-key): the user leaves the key empty then
      if (entry.apiKey && !headers.has('authorization')) headers.set('authorization', `Bearer ${entry.apiKey}`)
    }
    let response: Response
    try {
      // Through the proxy of the builtin entry, if it is on and has one; `''` goes direct
      response = await this.ctx.http.fetch(`${entry.baseUrl}${path}`, { ...init, headers }, entry.proxy ? undefined : { proxyAgent: '' })
    } catch (e) {
      throw transportError(e, entry, callerSignal)
    }
    if (!response.ok) throw await answerError(entry, response)
    if (recordStats) this.statsOf(entry.name).latency = Date.now() - started
    return response
  }
}

function info(entry: AiEntry): AiInfo {
  const result: AiInfo = { name: entry.name, models: [...entry.models], model: entry.models[0] ?? '', proxy: entry.proxy, tools: entry.tools ?? true }
  // The entry already has its trailing slash and action suffix removed. Match the canonical authority
  // without URL-parser aliases or dot-segment rewriting, and keep the API path case-sensitive.
  const officialOpenAiPath = /^https:\/\/api\.openai\.com(?::443)?(\/.*)$/i.exec(entry.baseUrl)?.[1]
  if (officialOpenAiPath === '/v1') result.provider = 'openai'
  else if (isOfficialGeminiUrl(entry.baseUrl)) result.provider = 'gemini'
  else if (isOfficialAnthropicUrl(entry.baseUrl)) result.provider = 'anthropic'
  if (isGeminiEndpoint(entry)) result.apiType = 'gemini'
  else if (isAnthropicEndpoint(entry)) result.apiType = 'anthropic'
  return result
}

function post(body: unknown): RequestInit {
  return { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }
}

function withSignal(signal: AbortSignal, callerSignal?: AbortSignal): AbortSignal {
  return callerSignal ? AbortSignal.any([signal, callerSignal]) : signal
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason)
    const abort = () => {
      clearTimeout(timer)
      reject(signal.reason)
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', abort)
      resolve()
    }, ms)
    signal.addEventListener('abort', abort, { once: true })
  })
}

/** Aborts after `ms` without progress; touch() starts the wait over */
class IdleTimeout {
  private readonly controller = new AbortController()
  private timer: ReturnType<typeof setTimeout>

  constructor(private readonly ms: number) {
    this.timer = this.arm()
  }

  get signal(): AbortSignal {
    return this.controller.signal
  }

  touch() {
    clearTimeout(this.timer)
    this.timer = this.arm()
  }

  clear() {
    clearTimeout(this.timer)
  }

  private arm() {
    const timer = setTimeout(() => this.controller.abort(new DOMException(`nothing came for ${this.ms} ms`, 'TimeoutError')), this.ms)
    timer.unref?.()
    return timer
  }
}

const OPEN = '<think>'
const CLOSE = '</think>'

/** Some models (served by Ollama, among others) think aloud at the start of the answer itself */
function splitThinking(content: string): { text: string; thought?: string } {
  const match = content.match(/^\s*<think>([\s\S]*?)(?:<\/think>\s*|$)/)
  if (!match) return { text: content }
  return { text: content.slice(match[0].length), thought: match[1].trim() || undefined }
}

/** A piece of the answer, split into what is shown and what was thought */
interface Split {
  text: string
  thought: string
}

/** splitThinking() for a stream: holds back the start until it knows, then gives a <think> block apart */
class ThinkingFilter {
  private state: 'start' | 'thinking' | 'answer' = 'start'
  private held = ''

  push(piece: string): Split {
    if (this.state === 'answer') return { text: piece, thought: '' }
    this.held += piece
    if (this.state === 'start') {
      const head = this.held.trimStart()
      if (head.length < OPEN.length && OPEN.startsWith(head)) return { text: '', thought: '' }
      if (!head.startsWith(OPEN)) return { text: this.release(), thought: '' }
      this.state = 'thinking'
      this.held = head.slice(OPEN.length)
    }
    const end = this.held.indexOf(CLOSE)
    if (end < 0) {
      // Only what may be the start of the closing tag is kept
      const thought = this.held.slice(0, Math.max(0, this.held.length - (CLOSE.length - 1)))
      this.held = this.held.slice(thought.length)
      return { text: '', thought }
    }
    const thought = this.held.slice(0, end)
    const text = this.held.slice(end + CLOSE.length).trimStart()
    this.state = 'answer'
    this.held = ''
    return { text, thought }
  }

  /** What is held back when the stream ends: the whole answer, when it was shorter than `<think>`, or a thought left open */
  end(): Split {
    const thinking = this.state === 'thinking'
    const held = this.release()
    return thinking ? { text: '', thought: held } : { text: held, thought: '' }
  }

  private release(): string {
    const held = this.held
    this.state = 'answer'
    this.held = ''
    return held
  }
}

/** Server-sent events: only `data:` lines carry the chunks; comments and `event:` lines do not. `[DONE]` ends them */
async function* events(body: AsyncIterable<Uint8Array>, idle: IdleTimeout): AsyncGenerator<Record<string, any>> {
  const decoder = new TextDecoder()
  let buffer = ''
  for await (const chunk of body) {
    idle.touch()
    buffer += decoder.decode(chunk, { stream: true })
    for (let end = buffer.indexOf('\n'); end >= 0; end = buffer.indexOf('\n')) {
      const line = buffer.slice(0, end).trim()
      buffer = buffer.slice(end + 1)
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (data === '[DONE]') return
      const json = parseJson(data)
      if (json && typeof json === 'object') yield json as Record<string, any>
    }
  }
}

interface PendingCall {
  index: number
  id: string
  name: string
  arguments: string
  thoughtSignature?: string
}

/** A streamed answer put together: gives the text and the thinking as they come, the calls once the answer ends */
class StreamedAnswer {
  private readonly thinking = new ThinkingFilter()
  private readonly pending: PendingCall[] = []
  private calls?: ToolCall[]
  /** The first chunk's own fields (id, created...), for `raw` */
  private head?: Record<string, any>
  private content = ''
  private text = ''
  private reasoning = ''
  private thought = ''
  private usage?: Record<string, any>
  private finishReason?: string

  constructor(private readonly ai: string, private model: string) {}

  *push(json: Record<string, any>): Generator<StreamChunk> {
    const { choices, usage, ...head } = json
    this.head ??= head
    if (typeof json.model === 'string' && json.model) this.model = json.model
    // In the last chunk; OpenAI's comes after it, without choices, and only when asked for (`stream_options`)
    if (usage && typeof usage === 'object') this.usage = usage
    const choice = Array.isArray(choices) ? choices[0] : undefined
    const delta = choice?.delta
    if (typeof delta?.reasoning_content === 'string' && delta.reasoning_content) {
      this.reasoning += delta.reasoning_content
      yield { type: 'reasoning', text: delta.reasoning_content }
    }
    const piece = textOf(delta?.content)
    if (piece) {
      this.content += piece
      yield* this.shown(this.thinking.push(piece))
    }
    if (Array.isArray(delta?.tool_calls)) for (const fragment of delta.tool_calls) this.add(fragment)
    if (choice?.finish_reason) this.finishReason = choice.finish_reason
  }

  /** What was held back, then the calls: complete now */
  *end(): Generator<StreamChunk> {
    yield* this.shown(this.thinking.end())
    for (const call of this.toolCalls()) yield { type: 'tool-call', call }
  }

  result(): ChatResult {
    const toolCalls = this.toolCalls()
    const reasoning = this.reasoning || this.thought.trim()
    const message = {
      role: 'assistant',
      content: this.content || (toolCalls.length ? null : ''),
      ...this.reasoning ? { reasoning_content: this.reasoning } : {},
      ...toolCalls.length ? { tool_calls: toolCalls.map(toolCallOf) } : {},
    }
    return {
      text: this.text,
      ai: this.ai,
      model: this.model,
      usage: usageOf(this.usage),
      finishReason: this.finishReason,
      ...reasoning ? { reasoning } : {},
      ...toolCalls.length ? { toolCalls } : {},
      raw: {
        ...this.head,
        object: 'chat.completion',
        choices: [{ index: 0, message, finish_reason: this.finishReason ?? null }],
        ...this.usage ? { usage: this.usage } : {},
      },
    }
  }

  /** A call comes in fragments under its `index`: the id and name first, then the arguments a piece at a time */
  private add(fragment: any) {
    if (!fragment || typeof fragment !== 'object') return
    const id = typeof fragment.id === 'string' ? fragment.id : ''
    // Some providers leave the index out: a new id starts a call then, and a fragment without one goes on the last
    let call = typeof fragment.index === 'number'
      ? this.pending.find(item => item.index === fragment.index)
      : id ? this.pending.find(item => item.id === id) : this.pending.at(-1)
    if (!call) {
      call = { index: typeof fragment.index === 'number' ? fragment.index : this.pending.length, id: '', name: '', arguments: '' }
      this.pending.push(call)
    }
    call.id ||= id
    if (typeof fragment.function?.name === 'string') call.name ||= fragment.function.name
    call.arguments += argumentsOf(fragment.function?.arguments)
    const sig = openAiThoughtSignatureOf(fragment)
    if (sig) call.thoughtSignature ||= sig
  }

  /** Fixed when first asked for, so the chunks and the result give the same ids */
  private toolCalls(): ToolCall[] {
    this.calls ??= [...this.pending].sort((a, b) => a.index - b.index)
      .map(call => ({
        id: call.id || missingId(),
        name: call.name,
        arguments: call.arguments,
        ...call.thoughtSignature ? { thoughtSignature: call.thoughtSignature } : {},
      }))
    return this.calls
  }

  private *shown({ text, thought }: Split): Generator<StreamChunk> {
    // From its first word: what follows `<think>` is mostly a line break
    const fresh = this.thought ? thought : thought.trimStart()
    if (fresh) {
      this.thought += fresh
      yield { type: 'reasoning', text: fresh }
    }
    if (text) {
      this.text += text
      yield { type: 'text', text }
    }
  }
}

async function readJson(response: Response, entry: AiEntry, callerSignal?: AbortSignal): Promise<Record<string, any> | undefined> {
  try {
    return await response.json()
  } catch (e) {
    // The timeout runs on while the answer comes in
    if ((e as Error)?.name !== 'SyntaxError') throw transportError(e, entry, callerSignal)
  }
}

function answerOf(entry: AiEntry, data: Record<string, any> | undefined, model: string): ChatResult {
  const choice = data?.choices?.[0]
  const toolCalls = toolCallsOf(choice?.message?.tool_calls)
  // An answer of calls only may have no content, or a null one
  const content = textOf(choice?.message?.content) ?? (toolCalls ? '' : undefined)
  if (!data || content === undefined) {
    const finish = choice?.finish_reason ? ` (finish_reason: ${choice.finish_reason})` : ''
    throw new AiError(`${entry.name} gave no message in its answer${finish}`, 'response', { ai: entry.name })
  }
  const { text, thought } = splitThinking(content)
  // DeepSeek and others answer with the thinking apart
  const reasoning = typeof choice.message.reasoning_content === 'string' && choice.message.reasoning_content
    ? choice.message.reasoning_content
    : thought
  return {
    text,
    ai: entry.name,
    model: typeof data.model === 'string' && data.model ? data.model : model,
    usage: usageOf(data.usage),
    finishReason: choice.finish_reason ?? undefined,
    ...reasoning ? { reasoning } : {},
    ...toolCalls ? { toolCalls } : {},
    raw: data,
  }
}

function usageOf(usage: Record<string, any> | undefined): ChatResult['usage'] {
  if (!usage || typeof usage !== 'object') return undefined
  const input = Number(usage.prompt_tokens) || 0
  const output = Number(usage.completion_tokens) || 0
  const cacheRead = Number(
    usage.prompt_tokens_details?.cached_tokens
    ?? usage.prompt_cache_hit_tokens
    ?? usage.cache_read_input_tokens,
  ) || 0
  const cacheWrite = Number(usage.cache_creation_input_tokens) || 0
  return {
    input,
    output,
    ...cacheRead > 0 ? { cacheRead } : {},
    ...cacheWrite > 0 ? { cacheWrite } : {},
  }
}

/** Gemini's OpenAI-compatible endpoint attaches thought signatures under `extra_content.google.thought_signature` */
function openAiThoughtSignatureOf(call: any): string | undefined {
  const sig = call?.extra_content?.google?.thought_signature ?? call?.thought_signature
  return typeof sig === 'string' && sig ? sig : undefined
}

/** OpenAI's `tool_calls`; ones without a `function`, for tools of other kinds, are left out */
function toolCallsOf(list: unknown): ToolCall[] | undefined {
  if (!Array.isArray(list)) return
  const calls = list.filter(call => call?.function && typeof call.function === 'object').map((call): ToolCall => {
    const sig = openAiThoughtSignatureOf(call)
    return {
      id: typeof call.id === 'string' && call.id ? call.id : missingId(),
      name: typeof call.function.name === 'string' ? call.function.name : '',
      arguments: argumentsOf(call.function.arguments),
      ...sig ? { thoughtSignature: sig } : {},
    }
  })
  return calls.length ? calls : undefined
}

/** The string the model wrote, as it is, even when it is no JSON; the object a few providers give becomes one */
function argumentsOf(value: unknown): string {
  if (typeof value === 'string') return value
  return value === undefined || value === null ? '' : JSON.stringify(value)
}

/** For providers that give a call no id: its result has to name the call it answers */
function missingId(): string {
  return `call_${randomUUID().replaceAll('-', '')}`
}

function toolCallOf(call: ToolCall) {
  return {
    id: call.id,
    type: 'function',
    function: { name: call.name, arguments: call.arguments },
    ...call.thoughtSignature ? { extra_content: { google: { thought_signature: call.thoughtSignature } } } : {},
  }
}

function toolOf(tool: ToolSpec) {
  return { type: 'function', function: { name: tool.name, description: tool.description, parameters: tool.parameters } }
}

function requireModel(entry: AiEntry, options: ChatOptions): string {
  const model = options.model?.trim() || entry.models[0]
  if (!model) throw new AiError(`${entry.name} 没有可用模型，请在调用插件中选择模型，或在 AI 服务添加模型`, 'config', { ai: entry.name })
  return model
}

function wantsResponses(error: AiError): boolean {
  return error.status === 400 && NEEDS_RESPONSES.test(error.message)
}

function requestBody(entry: AiEntry, input: string | ChatMessage[], options: ChatOptions): Record<string, unknown> {
  const messages: ChatMessage[] = typeof input === 'string' ? [{ role: 'user', content: input }] : input
  const model = requireModel(entry, options)
  // An empty list is refused, and so is `tool_choice` without one
  const tools = options.tools?.length
    ? { tools: options.tools.map(toolOf), ...options.toolChoice ? { tool_choice: options.toolChoice } : {} }
    : {}
  const reasoning = sendsReasoning(entry, { ...entry.body, model, ...tools, ...options.body })
  return {
    ...entry.body,
    model,
    messages: messagesOf(messages, reasoning),
    ...tools,
    ...options.temperature === undefined ? {} : { temperature: options.temperature },
    ...options.maxTokens === undefined ? {} : { max_tokens: options.maxTokens },
    ...options.reasoningEffort === undefined ? {} : { reasoning_effort: options.reasoningEffort },
    ...options.body,
  }
}

/**
 * The messages as the API takes them. Tool messages take text only (OpenAI's and most others'), so the images of the
 * results go in one user message after the run of tool messages, each call's after a line naming it, and the text
 * says so. Not between them: calls left without a result before the next message are refused
 */
function messagesOf(messages: ChatMessage[], reasoning: boolean): Record<string, unknown>[] {
  const result: Record<string, unknown>[] = []
  let images: Record<string, unknown>[] = []
  for (const message of messages) {
    if (message.role !== 'tool' && images.length) {
      result.push({ role: 'user', content: images })
      images = []
    }
    if (message.role === 'tool') {
      const parts = typeof message.content === 'string' ? [] : message.content
      const pictures = parts.filter(part => part.type === 'image')
      let text = typeof message.content === 'string'
        ? message.content
        : parts.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('\n')
      if (pictures.length) {
        images.push({ type: 'text', text: `Images from tool call ${message.toolCallId}:` }, ...pictures.map(partOf))
        text = [text, `[${pictures.length} image(s) in the user message after the tool results]`].filter(Boolean).join('\n')
      }
      result.push({ role: 'tool', tool_call_id: message.toolCallId, content: text })
    } else if (message.role === 'assistant') {
      const calls = message.toolCalls?.length ? message.toolCalls : undefined
      const content = contentOf(message.content)
      result.push({
        role: 'assistant',
        // `null` with calls only, as OpenAI answers them: some refuse an empty text
        content: calls && !content.length ? null : content,
        ...reasoning && message.reasoning ? { reasoning_content: message.reasoning } : {},
        ...calls ? { tool_calls: calls.map(toolCallOf) } : {},
      })
    } else {
      result.push({ role: message.role, content: contentOf(message.content) })
    }
  }
  if (images.length) result.push({ role: 'user', content: images })
  return result
}

function contentOf(content: string | ChatPart[]) {
  return typeof content === 'string' ? content : content.map(partOf)
}

/**
 * Whether assistant messages carry their `reasoning` back, as `reasoning_content`. The rule of DeepSeek's thinking
 * mode (https://api-docs.deepseek.com/guides/thinking_mode, as of 2026-12): in a request with `tools`, the
 * reasoning_content of every earlier answer must come back, of answers without calls too, or it answers 400; in one
 * without, it is not needed and is ignored. `auto` keeps to that rule for DeepSeek, known by its address or by the
 * model's name, and sends it to no one else: other providers may refuse a field they do not know
 */
function sendsReasoning(entry: AiEntry, body: Record<string, unknown>): boolean {
  const mode = entry.sendReasoning ?? 'auto'
  if (mode === 'never' || (mode === 'auto' && !isDeepSeek(entry.baseUrl, String(body.model)))) return false
  return Array.isArray(body.tools) && body.tools.length > 0
}

/** Its own API, or a DeepSeek model served elsewhere (`deepseek-ai/DeepSeek-V3.2`...) */
function isDeepSeek(baseUrl: string, model: string): boolean {
  return /^https?:\/\/(?:[\w-]+\.)*deepseek\.com(?::\d+)?(?:\/|$)/i.test(baseUrl) || /deepseek/i.test(model)
}

/** Optional fields some models refuse outright: dropped automatically on 400 */
const DROPPABLE = ['temperature', 'top_p', 'presence_penalty', 'frequency_penalty', 'reasoning_effort', 'reasoning']
const UNSUPPORTED_REASONING = /(?:unsupported|unrecognized|unknown|invalid)[^.\n]*(?:parameter|argument|field)[^.\n]*['"`]?(reasoning_effort|reasoning)['"`]?/i

/** The body without the field a 400 names, or undefined when that is not something to fix this way */
function withoutRefused(body: Record<string, unknown>, error: AiError): Record<string, unknown> | undefined {
  if (error.status !== 400) return
  const param = error.param && error.param in body
    ? error.param
    : error.param?.startsWith('reasoning.') && 'reasoning' in body
      ? 'reasoning'
      : (() => {
          const match = UNSUPPORTED_REASONING.exec(error.message)?.[1]
          return match && match in body ? match : undefined
        })()
  if (!param) return
  const { [param]: value, ...rest } = body
  if (param === 'max_tokens') return { ...rest, max_completion_tokens: value }
  if (DROPPABLE.includes(param)) return rest
}

const TRANSIENT_STATUS = [500, 502, 503, 504, 529]
/** The connection dropped, so the request may not have reached the provider */
const DROPPED = ['ECONNRESET', 'EPIPE', 'UND_ERR_SOCKET']

function transient(error: AiError): boolean {
  if (error.kind === 'server') return TRANSIENT_STATUS.includes(error.status ?? 0)
  return error.kind === 'network' && DROPPED.includes(error.code ?? '')
}

function partOf(part: ChatPart) {
  if (part.type === 'text') return { type: 'text', text: part.text }
  const url = 'url' in part ? part.url : dataUrl(part.data, part.mime)
  return { type: 'image_url', image_url: { url } }
}

function dataUrl(data: ArrayBuffer | Uint8Array, mime?: string): string {
  const bytes = Buffer.from(data instanceof Uint8Array ? data : new Uint8Array(data))
  return `data:${mime || sniff(bytes) || 'image/png'};base64,${bytes.toString('base64')}`
}

export function sniff(bytes: Uint8Array): string | undefined {
  const starts = (...signature: number[]) => signature.every((byte, i) => bytes[i] === byte)
  if (starts(0x89, 0x50, 0x4e, 0x47)) return 'image/png'
  if (starts(0xff, 0xd8, 0xff)) return 'image/jpeg'
  if (starts(0x47, 0x49, 0x46, 0x38)) return 'image/gif'
  if (starts(0x52, 0x49, 0x46, 0x46) && bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50) return 'image/webp'
  if (starts(0x42, 0x4d)) return 'image/bmp'
}

/** A message's content: a string, or (some providers) a list of parts */
function textOf(content: unknown): string | undefined {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) return content.map(part => (typeof part?.text === 'string' ? part.text : '')).join('')
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return undefined
  }
}

/** OpenAI's `{ error: { message } }`, Gemini's `[{ error: { message } }]`, and the shapes others answer in */
function errorMessage(data: unknown): string {
  if (typeof data === 'string') return data.trim().slice(0, 300)
  const unwrapped = Array.isArray(data) ? data[0] : data
  const body = unwrapped as Record<string, any> | undefined
  const message = body?.error?.message ?? body?.error ?? body?.message ?? body?.msg
  return typeof message === 'string' ? message.slice(0, 300) : JSON.stringify(body ?? '').slice(0, 300)
}

/** OpenAI's `error.code`, Gemini's `error.status` / `details[].reason`, else `type` */
function codeOf(error: unknown): string | undefined {
  const { code, type, status, details } = (error && typeof error === 'object' ? error : {}) as Record<string, unknown>
  if (Array.isArray(details)) {
    const reason = details.find(item => item && typeof item === 'object' && typeof (item as Record<string, unknown>).reason === 'string') as { reason: string } | undefined
    if (reason) return reason.reason
  }
  if (typeof code === 'string' && code) return code
  if (typeof status === 'string' && status) return status
  const value = code ?? type
  return typeof value === 'string' || typeof value === 'number' ? String(value) : undefined
}

async function answerError(entry: AiEntry, response: Response): Promise<AiError> {
  const text = await response.text().catch(() => '')
  const parsed = parseJson(text)
  const data = (Array.isArray(parsed) ? parsed[0] : parsed) as Record<string, any> | undefined
  const detail = errorMessage(data ?? text)
  const code = codeOf(data?.error)
  const param = typeof data?.error?.param === 'string' ? data.error.param : undefined
  const message = `${entry.name} answered ${response.status}${detail ? `: ${detail}` : ''}`
  return new AiError(message, kindOf(response.status, code, detail), { ai: entry.name, status: response.status, code, param })
}

/**
 * An empty balance, as the providers word it: DeepSeek answers 402, OpenAI 429 `insufficient_quota`, Kimi 429
 * `exceeded_current_quota_error`, Zhipu 429 "欠费", SiliconFlow 403 "balance is insufficient". Running into a
 * per-minute quota is a 429 of its own and stays a rate limit.
 */
const NO_BALANCE = /insufficient[ _]?(balance|funds|credit|quota)|balance (is )?(insufficient|not enough)|credit balance is too low|exceeded_current_quota|余额|欠费/i
/** Google Gemini returns HTTP 400 with `API_KEY_INVALID` / "API key not valid" for wrong keys */
const BAD_API_KEY = /api[_ ]key[_ ]?(?:invalid|not valid)|invalid api key/i

function kindOf(status: number, code: string | undefined, message: string): AiErrorKind {
  if (status === 402 || ((status === 400 || status === 403 || status === 429) && NO_BALANCE.test(`${code ?? ''} ${message}`))) return 'quota'
  if (status === 401 || status === 403 || (status === 400 && BAD_API_KEY.test(`${code ?? ''} ${message}`))) return 'auth'
  if (status === 429) return 'rate-limit'
  if (status >= 500) return 'server'
  return 'request'
}

function originOf(url: string): string {
  try {
    return new URL(url).origin
  } catch {
    return url
  }
}

function transportError(error: unknown, entry: AiEntry, callerSignal?: AbortSignal): unknown {
  // The caller's own abort is theirs to handle
  if (callerSignal?.aborted) return callerSignal.reason
  if (error instanceof AiError) return error
  if ((error as Error)?.name === 'TimeoutError') return new AiError(`${entry.name} did not answer in time`, 'timeout', { ai: entry.name })
  // undici buries the cause (ECONNREFUSED, ENOTFOUND, ...) under "fetch failed"
  let cause = error as { message?: string; cause?: unknown; code?: string } | undefined
  while (cause?.cause) cause = cause.cause as typeof cause
  const code = (error as { code?: string })?.code ?? cause?.code
  const reason = code ?? cause?.message ?? String(error)
  return new AiError(`cannot reach ${entry.name} at ${originOf(entry.baseUrl)}: ${reason}`, 'network', { ai: entry.name, code })
}
