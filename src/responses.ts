import { randomUUID } from 'node:crypto'
import type { AiEntry } from './provider.js'
import type { ChatMessage, ChatOptions, ChatPart, ChatResult, StreamChunk, ToolCall, ToolSpec } from './types.js'

/** Fields of /chat/completions that /responses rejects */
const CHAT_ONLY_FIELDS = new Set(['stream_options', 'max_tokens', 'max_completion_tokens', 'reasoning_effort', 'n', 'logprobs', 'top_logprobs'])

function missingId(): string {
  return `call_${randomUUID().replaceAll('-', '')}`
}

function imageUrlOf(part: Extract<ChatPart, { type: 'image' }>, dataUrl: (data: ArrayBuffer | Uint8Array, mime?: string) => string): string {
  return 'url' in part ? part.url : dataUrl(part.data, part.mime)
}

function inputPartOf(part: ChatPart, dataUrl: (data: ArrayBuffer | Uint8Array, mime?: string) => string) {
  if (part.type === 'text') return { type: 'input_text', text: part.text }
  return { type: 'input_image', image_url: imageUrlOf(part, dataUrl) }
}

function outputTextOf(content: string | ChatPart[]): string {
  if (typeof content === 'string') return content
  return content.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('\n')
}

export function responsesInputOf(
  messages: ChatMessage[],
  dataUrl: (data: ArrayBuffer | Uint8Array, mime?: string) => string,
): Record<string, unknown>[] {
  const input: Record<string, unknown>[] = []
  let images: Record<string, unknown>[] = []

  const flushImages = () => {
    if (!images.length) return
    input.push({ type: 'message', role: 'user', content: images })
    images = []
  }

  for (const message of messages) {
    if (message.role !== 'tool') flushImages()
    if (message.role === 'tool') {
      const parts = typeof message.content === 'string' ? [] : message.content
      const pictures = parts.filter((part): part is Extract<ChatPart, { type: 'image' }> => part.type === 'image')
      let text = typeof message.content === 'string'
        ? message.content
        : parts.flatMap(part => (part.type === 'text' ? [part.text] : [])).join('\n')
      if (pictures.length) {
        images.push(
          { type: 'input_text', text: `Images from tool call ${message.toolCallId}:` },
          ...pictures.map(part => inputPartOf(part, dataUrl)),
        )
        text = [text, `[${pictures.length} image(s) in the user message after the tool results]`].filter(Boolean).join('\n')
      }
      input.push({ type: 'function_call_output', call_id: message.toolCallId, output: text })
    } else if (message.role === 'assistant') {
      const text = outputTextOf(message.content)
      if (text) {
        input.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text }] })
      }
      for (const call of message.toolCalls ?? []) {
        input.push({
          type: 'function_call',
          call_id: call.id,
          name: call.name,
          arguments: call.arguments,
        })
      }
    } else {
      const content = typeof message.content === 'string'
        ? message.content
        : message.content.map(part => inputPartOf(part, dataUrl))
      input.push({ type: 'message', role: message.role, content })
    }
  }
  flushImages()
  return input
}

function responseToolOf(tool: ToolSpec) {
  return {
    type: 'function',
    name: tool.name,
    description: tool.description,
    parameters: tool.parameters,
    // Responses API defaults strict to true, which rejects optional parameters in standard JSON Schema
    strict: false,
  }
}

function stripChatOnly(record: Record<string, unknown> | undefined): Record<string, unknown> {
  if (!record) return {}
  return Object.fromEntries(Object.entries(record).filter(([key]) => !CHAT_ONLY_FIELDS.has(key)))
}

export function responsesRequestBody(
  entry: AiEntry,
  input: string | ChatMessage[],
  options: ChatOptions,
  dataUrl: (data: ArrayBuffer | Uint8Array, mime?: string) => string,
): Record<string, unknown> {
  const messages: ChatMessage[] = typeof input === 'string' ? [{ role: 'user', content: input }] : input
  const model = options.model?.trim() || entry.models[0]
  const tools = options.tools?.length
    ? { tools: options.tools.map(responseToolOf), ...options.toolChoice ? { tool_choice: options.toolChoice } : {} }
    : {}
  const effort = options.reasoningEffort
    ?? (typeof options.body?.reasoning_effort === 'string' ? options.body.reasoning_effort : undefined)
    ?? (typeof entry.body?.reasoning_effort === 'string' ? entry.body.reasoning_effort : undefined)
  const baseBody: Record<string, unknown> = {
    store: false,
    ...stripChatOnly(entry.body),
    model,
    input: responsesInputOf(messages, dataUrl),
    ...tools,
    ...options.temperature === undefined ? {} : { temperature: options.temperature },
    ...options.maxTokens === undefined ? {} : { max_output_tokens: options.maxTokens },
    ...stripChatOnly(options.body),
  }
  if (effort) {
    const existing = baseBody.reasoning && typeof baseBody.reasoning === 'object' && !Array.isArray(baseBody.reasoning)
      ? baseBody.reasoning as Record<string, unknown>
      : {}
    if (existing.effort === undefined) {
      baseBody.reasoning = { ...existing, effort }
    }
  }
  return baseBody
}

function responsesUsageOf(usage: Record<string, any> | undefined): ChatResult['usage'] {
  if (!usage || typeof usage !== 'object') return undefined
  const input = Number(usage.input_tokens ?? usage.prompt_tokens) || 0
  const output = Number(usage.output_tokens ?? usage.completion_tokens) || 0
  const cacheRead = Number(
    usage.input_tokens_details?.cached_tokens
    ?? usage.prompt_tokens_details?.cached_tokens,
  ) || 0
  return {
    input,
    output,
    ...cacheRead > 0 ? { cacheRead } : {},
  }
}

function extractOutput(output: unknown): { text: string; reasoning: string; toolCalls: ToolCall[] } {
  const texts: string[] = []
  const reasonings: string[] = []
  const toolCalls: ToolCall[] = []
  if (!Array.isArray(output)) return { text: '', reasoning: '', toolCalls }
  for (const item of output) {
    if (!item || typeof item !== 'object') continue
    if (item.type === 'message' && Array.isArray(item.content)) {
      for (const part of item.content) {
        if (part?.type === 'output_text' && typeof part.text === 'string') texts.push(part.text)
        else if (part?.type === 'refusal' && typeof part.refusal === 'string') texts.push(part.refusal)
      }
    } else if (item.type === 'reasoning') {
      if (Array.isArray(item.summary)) {
        for (const part of item.summary) {
          if (typeof part?.text === 'string' && part.text) reasonings.push(part.text)
        }
      }
      if (Array.isArray(item.content)) {
        for (const part of item.content) {
          if (typeof part?.text === 'string' && part.text) reasonings.push(part.text)
        }
      }
    } else if (item.type === 'function_call') {
      const args = typeof item.arguments === 'string'
        ? item.arguments
        : item.arguments === undefined || item.arguments === null ? '' : JSON.stringify(item.arguments)
      toolCalls.push({
        id: (typeof item.call_id === 'string' && item.call_id) || (typeof item.id === 'string' && item.id) || missingId(),
        name: typeof item.name === 'string' ? item.name : '',
        arguments: args,
      })
    }
  }
  return { text: texts.join(''), reasoning: reasonings.join('\n').trim(), toolCalls }
}

export function responsesAnswerOf(entry: AiEntry, data: Record<string, any> | undefined, model: string): ChatResult | undefined {
  if (!data || typeof data !== 'object') return undefined
  const extracted = extractOutput(data.output)
  const text = extracted.text || (typeof data.output_text === 'string' ? data.output_text : '')
  if (!text && !extracted.toolCalls.length && !Array.isArray(data.output)) return undefined
  const finishReason = extracted.toolCalls.length
    ? 'tool_calls'
    : data.status === 'incomplete'
      ? (data.incomplete_details?.reason ?? 'length')
      : data.status === 'completed' ? 'stop' : typeof data.status === 'string' ? data.status : undefined
  return {
    text,
    ai: entry.name,
    model: typeof data.model === 'string' && data.model ? data.model : model,
    usage: responsesUsageOf(data.usage),
    finishReason,
    ...extracted.reasoning ? { reasoning: extracted.reasoning } : {},
    ...extracted.toolCalls.length ? { toolCalls: extracted.toolCalls } : {},
    raw: data,
  }
}

interface PendingFunctionCall {
  order: number
  itemId: string
  callId: string
  name: string
  arguments: string
}

/** Assembles OpenAI Responses API SSE events into the same StreamChunk / ChatResult shape as /chat/completions */
export class StreamedResponseAnswer {
  private readonly pending = new Map<string, PendingFunctionCall>()
  private nextOrder = 0
  private text = ''
  private reasoning = ''
  private finalResponse?: Record<string, any>
  private calls?: ToolCall[]

  constructor(private readonly ai: string, private model: string) {}

  *push(json: Record<string, any>): Generator<StreamChunk> {
    const type = json.type
    if (typeof json.response?.model === 'string' && json.response.model) this.model = json.response.model
    if (type === 'response.output_text.delta' && typeof json.delta === 'string' && json.delta) {
      this.text += json.delta
      yield { type: 'text', text: json.delta }
      return
    }
    if ((type === 'response.reasoning_summary_text.delta' || type === 'response.reasoning_text.delta')
      && typeof json.delta === 'string' && json.delta) {
      this.reasoning += json.delta
      yield { type: 'reasoning', text: json.delta }
      return
    }
    if (type === 'response.output_item.added' && json.item?.type === 'function_call') {
      const key = this.keyOf(json.output_index, json.item.id)
      const entry = this.ensureCall(key, json.output_index)
      if (typeof json.item.id === 'string' && json.item.id) entry.itemId = json.item.id
      if (typeof json.item.call_id === 'string' && json.item.call_id) entry.callId = json.item.call_id
      if (typeof json.item.name === 'string' && json.item.name) entry.name = json.item.name
      if (typeof json.item.arguments === 'string' && json.item.arguments) entry.arguments = json.item.arguments
      return
    }
    if (type === 'response.function_call_arguments.delta' && typeof json.delta === 'string') {
      const key = this.keyOf(json.output_index, json.item_id)
      const entry = this.ensureCall(key, json.output_index)
      entry.arguments += json.delta
      return
    }
    if (type === 'response.function_call_arguments.done') {
      const key = this.keyOf(json.output_index, json.item_id)
      const entry = this.ensureCall(key, json.output_index)
      if (typeof json.name === 'string' && json.name) entry.name = json.name
      if (typeof json.arguments === 'string') entry.arguments = json.arguments
      return
    }
    if (type === 'response.output_item.done' && json.item?.type === 'function_call') {
      const key = this.keyOf(json.output_index, json.item.id)
      const entry = this.ensureCall(key, json.output_index)
      if (typeof json.item.id === 'string' && json.item.id) entry.itemId = json.item.id
      if (typeof json.item.call_id === 'string' && json.item.call_id) entry.callId = json.item.call_id
      if (typeof json.item.name === 'string' && json.item.name) entry.name = json.item.name
      if (typeof json.item.arguments === 'string') entry.arguments = json.item.arguments
      return
    }
    if (type === 'response.completed' || type === 'response.incomplete') {
      if (json.response && typeof json.response === 'object') this.finalResponse = json.response
    }
  }

  *end(): Generator<StreamChunk> {
    if (!this.text && this.finalResponse) {
      const extracted = extractOutput(this.finalResponse.output)
      if (extracted.text) {
        this.text = extracted.text
        yield { type: 'text', text: extracted.text }
      }
      if (!this.reasoning && extracted.reasoning) {
        this.reasoning = extracted.reasoning
        yield { type: 'reasoning', text: extracted.reasoning }
      }
    }
    for (const call of this.toolCalls()) yield { type: 'tool-call', call }
  }

  result(): ChatResult {
    const toolCalls = this.toolCalls()
    const final = this.finalResponse
    const extracted = final ? extractOutput(final.output) : undefined
    const text = this.text || extracted?.text || ''
    const reasoning = this.reasoning || extracted?.reasoning || ''
    const finishReason = toolCalls.length
      ? 'tool_calls'
      : final?.status === 'incomplete'
        ? (final.incomplete_details?.reason ?? 'length')
        : final?.status === 'completed' ? 'stop' : typeof final?.status === 'string' ? final.status : undefined
    return {
      text,
      ai: this.ai,
      model: typeof final?.model === 'string' && final.model ? final.model : this.model,
      usage: responsesUsageOf(final?.usage),
      finishReason,
      ...reasoning ? { reasoning } : {},
      ...toolCalls.length ? { toolCalls } : {},
      raw: final ?? { object: 'response', model: this.model, output: [] },
    }
  }

  private keyOf(outputIndex: unknown, itemId: unknown): string {
    if (typeof outputIndex === 'number') return `idx:${outputIndex}`
    if (typeof itemId === 'string' && itemId) return `id:${itemId}`
    return `seq:${this.pending.size}`
  }

  private ensureCall(key: string, outputIndex: unknown): PendingFunctionCall {
    let entry = this.pending.get(key)
    if (!entry) {
      entry = {
        order: typeof outputIndex === 'number' ? outputIndex : this.nextOrder++,
        itemId: '',
        callId: '',
        name: '',
        arguments: '',
      }
      this.pending.set(key, entry)
    }
    return entry
  }

  private toolCalls(): ToolCall[] {
    if (this.calls) return this.calls
    const fromStream = [...this.pending.values()]
      .sort((a, b) => a.order - b.order)
      .map(call => ({ id: call.callId || call.itemId || missingId(), name: call.name, arguments: call.arguments }))
    if (fromStream.length) {
      this.calls = fromStream
      return this.calls
    }
    this.calls = this.finalResponse ? extractOutput(this.finalResponse.output).toolCalls : []
    return this.calls
  }
}
