// What other plugins see of the provider: `inject: ['ai']`, then `ctx.ai`. They import these types only
// (`import type ... from '@luckylillia-dev/plugin-aiprovider'`), never the code.

export type ApiType = 'openai' | 'gemini' | 'anthropic'

export interface AiInfo {
  /** The provider endpoint a plugin passes as `ai` */
  name: string
  /** Models available for plugins to choose from */
  models: string[]
  /** @deprecated The first configured model; select a model explicitly with `ChatOptions.model` */
  model?: string
  /** Goes through the builtin proxy when one is set */
  proxy: boolean
  /** Recognizes the official API endpoint only; does not guarantee account permissions or a successful probe. */
  provider?: 'openai' | 'gemini' | 'anthropic'
  /** Protocol format when not default OpenAI-compatible */
  apiType?: ApiType
  /**
   * The user says its models take `ChatOptions.tools` (on unless turned off). Only a mark: tools
   * are sent either way. Left out by providers before 1.1
   */
  tools?: boolean
}

/** A config field with `.role('ai-model')` lets the user choose both values. */
export interface AiModelSelection {
  ai: string
  model: string
}

export type ChatPart =
  | { type: 'text'; text: string }
  /** An http(s) or data: URL. QQ image links expire and refuse other sites, so send QQ images as data */
  | { type: 'image'; url: string }
  /** Sent along as a data: URL; the type is read from the bytes when left out */
  | { type: 'image'; data: ArrayBuffer | Uint8Array; mime?: string }

/** A function the model may call; its name keeps to `a-z A-Z 0-9 _ -`, at most 64 characters */
export interface ToolSpec {
  name: string
  description: string
  /** JSON Schema of the arguments, an object */
  parameters: Record<string, unknown>
}

export interface ToolCall {
  /** Pairs the call with its result, the `toolCallId` of a `tool` message */
  id: string
  name: string
  /** The raw JSON string the model wrote, not always valid: the caller parses and checks it */
  arguments: string
  /** Opaque provider reasoning signature (e.g. Gemini `thoughtSignature`) that must round-trip in tool loops */
  thoughtSignature?: string
}

export type ChatMessage =
  | { role: 'system' | 'user'; content: string | ChatPart[] }
  | {
    role: 'assistant'
    /** May be empty when the answer was only tool calls */
    content: string | ChatPart[]
    /** As `ChatResult.toolCalls` gave them */
    toolCalls?: ToolCall[]
    /** As `ChatResult.reasoning` gave it. Keep it: it is sent back where the AI's rules want it (DeepSeek, with tools) */
    reasoning?: string
    /** As `ChatResult.thoughtSignature` gave it, for Gemini thinking continuity across turns */
    thoughtSignature?: string
  }
  /**
   * The result of a call. Its text goes as the tool message; images, which tool messages do not take, follow the
   * tool messages in a user message of their own
   */
  | { role: 'tool'; toolCallId: string; /** Optional function name; inferred from prior `toolCalls` when omitted */ name?: string; content: string | ChatPart[] }

export type ReasoningEffort = 'none' | 'low' | 'medium' | 'high' | 'xhigh'

export interface ChatOptions {
  /** By name; the default AI when left out or empty */
  ai?: string
  /** Model ID; the endpoint's first configured model when omitted or empty */
  model?: string
  /** Left out for models that refuse it (OpenAI's reasoning models) */
  temperature?: number
  /** Sent as `max_tokens`, or `max_completion_tokens` to models that want that */
  maxTokens?: number
  /** Reasoning effort for thinking models; mapped per protocol (`reasoning_effort`, `reasoning.effort`, or Gemini `thinkingConfig`) */
  reasoningEffort?: ReasoningEffort
  /** Milliseconds; the AI's own timeout when left out. For `stream()` and `streamChat()`, the longest wait for the next piece */
  timeout?: number
  signal?: AbortSignal
  /** More fields of the request body, over the ones the user set for the AI */
  body?: Record<string, unknown>
  /** Functions the model may call; an empty list sends none */
  tools?: ToolSpec[]
  /** Sent along with `tools` only; the provider's own choice (`auto`) when left out */
  toolChoice?: 'auto' | 'none' | 'required'
}

export interface TokenUsage {
  input: number
  output: number
  /** Input tokens served from provider prompt cache (a subset of `input`) */
  cacheRead?: number
  /** Input tokens written into provider prompt cache (e.g. Anthropic `cache_creation_input_tokens`) */
  cacheWrite?: number
}

export interface ChatResult {
  /** The answer, without the thinking some models put before it */
  text: string
  ai: string
  /** As the provider names it in the answer */
  model: string
  usage?: TokenUsage
  finishReason?: string
  /** The model's thinking: `reasoning_content`, Gemini thought parts, or a `<think>` block */
  reasoning?: string
  /** Opaque provider reasoning signature on non-tool-call answers (e.g. Gemini `thoughtSignature`) */
  thoughtSignature?: string
  /** The calls the model wants made, in order; left out when it made none. `finishReason` is then `tool_calls` mostly */
  toolCalls?: ToolCall[]
  /**
   * The provider's whole answer, for what the rest leaves out (refusals...). For `streamChat()`, one put together from
   * the pieces in the same shape
   */
  raw: Record<string, any>
}

export type StreamChunk =
  /** More of the answer, without the thinking */
  | { type: 'text'; text: string }
  /** More of the thinking */
  | { type: 'reasoning'; text: string }
  /** One call, complete: given once the model has written all of it */
  | { type: 'tool-call'; call: ToolCall }
  /** Last: the whole answer, as `chat()` gives it */
  | { type: 'done'; result: ChatResult }

/**
 * - `config`: no such AI, none set up, no model chosen, or an address that is not http(s)
 * - `auth`: 401 / 403, the key is wrong or lacks access
 * - `quota`: no balance or quota left (402, OpenAI's `insufficient_quota`...)
 * - `rate-limit`: 429
 * - `request`: another 4xx, e.g. an unknown model or an image the model cannot take
 * - `server`: 5xx
 * - `network`: no connection, e.g. a blocked address
 * - `timeout`
 * - `response`: an answer the provider cannot read
 */
export type AiErrorKind = 'config' | 'auth' | 'quota' | 'rate-limit' | 'request' | 'server' | 'network' | 'timeout' | 'response'

/** What the provider throws; tell the cases apart by `kind` (`instanceof` needs the code, which plugins do not import) */
export interface AiError extends Error {
  name: 'AiError'
  kind: AiErrorKind
  ai?: string
  /** The HTTP status, for an answer that was not a success */
  status?: number
  /** The provider's own error code (`context_length_exceeded`...), or for `network` the connection's (`ECONNREFUSED`) */
  code?: string
}

export interface AiProvider {
  /** The AIs the user set up, keys left out */
  list(): AiInfo[]
  /** One by name, the default one for no name; undefined when there is none */
  get(name?: string): AiInfo | undefined
  /** A string is one user message */
  chat(input: string | ChatMessage[], options?: ChatOptions): Promise<ChatResult>
  /** The reply as it is written, piece by piece, without the thinking some models put before it */
  stream(input: string | ChatMessage[], options?: ChatOptions): AsyncIterable<string>
  /**
   * stream() in full: text, thinking and tool calls as they come, then the whole answer. The timeout is the longest
   * wait for the next piece, as for stream()
   */
  streamChat(input: string | ChatMessage[], options?: ChatOptions): AsyncIterable<StreamChunk>
  /**
   * Any other call to the AI's API, its key and headers in place: `path` goes under the AI's address, e.g.
   * `/models`. Throws AiError for an answer that is not a success.
   */
  request(ai: string | undefined, path: string, init?: RequestInit & { timeout?: number }): Promise<Response>
}

declare module 'cordis' {
  interface Context {
    ai: AiProvider
  }
}
