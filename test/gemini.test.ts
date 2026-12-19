import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createTestApp, type TestApp } from '@luckylillia-dev/plugin-sdk/testing'
import * as Provider from '../src/index.js'
import { AiProviderService } from '../src/provider.js'
import type { AiError, ChatMessage, StreamChunk, ToolCall, ToolSpec } from '../src/types.js'
import { FakeAnswer, FakeCall, PNG, startFakeAi } from './fakeAi.js'

let app: TestApp
let fake: Awaited<ReturnType<typeof startFakeAi>>
let answer: (call: FakeCall) => FakeAnswer | undefined

const geminiAi = (name: string, extra: Partial<Provider.AiConfig> = {}): Partial<Provider.AiConfig> => ({
  name,
  apiType: 'gemini',
  baseUrl: `${fake.url}/v1beta`,
  apiKey: `gkey-${name}`,
  models: ['gemini-2.5-flash'],
  ...extra,
})

async function mount(config: Partial<Provider.Config>) {
  const fiber = await app.ctx.plugin(Provider, config)
  await vi.waitFor(() => expect(app.ctx.get('ai')).toBeTruthy())
  return fiber
}

async function webui(method: string, path: string, body?: unknown) {
  const provider = app.ctx.get('ai') as AiProviderService
  const response = await Provider.handle(provider, new Request(`http://bot/api/aiprovider${path}`, {
    method, body: body === undefined ? undefined : JSON.stringify(body),
  }))
  return { status: response.status, ...await response.json() as { success: boolean; data?: any; message?: string; kind?: string } }
}

const failure = (promise: Promise<unknown>) => promise.then(() => {
  throw new Error('expected a failure')
}, (e: AiError) => e)

async function collect<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const pieces: T[] = []
  for await (const item of stream) pieces.push(item)
  return pieces
}

function geminiReply(parts: Record<string, unknown>[], extra: Record<string, unknown> = {}) {
  return {
    modelVersion: 'gemini-2.5-flash',
    candidates: [{ content: { role: 'model', parts }, finishReason: 'STOP' }],
    usageMetadata: { promptTokenCount: 20, cachedContentTokenCount: 14, candidatesTokenCount: 10, thoughtsTokenCount: 5, totalTokenCount: 35 },
    ...extra,
  }
}

beforeEach(async () => {
  answer = () => ({ json: geminiReply([{ text: 'OK' }]) })
  fake = await startFakeAi(call => answer(call))
  app = await createTestApp()
})

afterEach(async () => {
  await app.dispose()
  await fake.close()
})

describe('Gemini native API support', () => {
  it('recognizes official Gemini endpoints, normalizes URLs, and keeps /v1beta/openai as OpenAI', async () => {
    await mount({
      ais: [
        { name: 'bare', baseUrl: 'https://generativelanguage.googleapis.com', apiKey: 'k1', models: ['gemini-2.5-flash'] },
        { name: 'v1beta', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/', apiKey: 'k2', models: ['gemini-2.5-pro'] },
        { name: 'pasted', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse', apiKey: 'k3', models: [] },
        { name: 'proxy', apiType: 'gemini', baseUrl: `${fake.url}/v1beta`, apiKey: 'k4', models: ['gemini-3-pro-preview'] },
        { name: 'compat', baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', apiKey: 'k5', models: ['gemini-2.5-flash'] },
      ],
    })
    const list = app.ctx.ai.list()
    expect(list[0]).toMatchObject({ name: 'bare', provider: 'gemini', apiType: 'gemini' })
    expect(list[1]).toMatchObject({ name: 'v1beta', provider: 'gemini', apiType: 'gemini' })
    expect(list[2]).toMatchObject({ name: 'pasted', provider: 'gemini', apiType: 'gemini' })
    expect(list[3]).toMatchObject({ name: 'proxy', apiType: 'gemini' })
    expect(list[3]).not.toHaveProperty('provider')
    expect(list[4]).not.toHaveProperty('provider')
    expect(list[4]).not.toHaveProperty('apiType')
    expect(Provider.baseUrlOf('https://generativelanguage.googleapis.com')).toBe('https://generativelanguage.googleapis.com/v1beta')
    expect(Provider.baseUrlOf('https://proxy.example.com/v1beta/models/gemini-2.5-flash:generateContent', 'gemini')).toBe('https://proxy.example.com/v1beta')
  })

  it('authenticates with x-goog-api-key (not Bearer) and discovers generateContent models', async () => {
    await mount({ ais: [geminiAi('g')] })
    answer = (call) => {
      if (call.path === '/v1beta/models?pageSize=1000') {
        return {
          json: {
            models: [
              { name: 'models/gemini-2.5-flash', supportedGenerationMethods: ['generateContent', 'countTokens'] },
              { name: 'models/text-embedding-004', supportedGenerationMethods: ['embedContent'] },
              { name: 'models/gemini-3-pro-preview', supportedGenerationMethods: ['generateContent'] },
              { name: 'models/gemini-2.5-flash', supportedGenerationMethods: ['generateContent'] },
            ],
          },
        }
      }
      return undefined
    }
    const res = await webui('POST', '/models', { draft: geminiAi('g') })
    expect(res).toEqual({ status: 200, success: true, data: { models: ['gemini-2.5-flash', 'gemini-3-pro-preview'] } })
    expect(fake.calls[0].method).toBe('GET')
    expect(fake.calls[0].headers['x-goog-api-key']).toBe('gkey-g')
    expect(fake.calls[0].headers.authorization).toBeUndefined()
  })

  it('sends systemInstruction, multimodal images (bytes, data URL, http URL), generationConfig and strips OpenAI-only body fields', async () => {
    await mount({ ais: [geminiAi('g', { body: { enable_thinking: false } })] })
    const dataUrl = `data:image/jpeg;base64,${PNG.toString('base64')}`
    const result = await app.ctx.ai.chat([
      { role: 'system', content: '你是助手' },
      {
        role: 'user',
        content: [
          { type: 'text', text: '看图' },
          { type: 'image', data: PNG },
          { type: 'image', url: dataUrl },
          { type: 'image', url: 'https://example.com/a.webp' },
        ],
      },
    ], {
      model: 'models/gemini-2.5-flash',
      temperature: 0.2,
      maxTokens: 256,
      // Harness sends stream_options on every request; Gemini must strip it cleanly
      body: { stream_options: { include_usage: true } },
    })

    expect(result).toMatchObject({
      text: 'OK',
      ai: 'g',
      model: 'gemini-2.5-flash',
      usage: { input: 20, output: 15, cacheRead: 14 },
      finishReason: 'stop',
    })
    expect(fake.calls[0].path).toBe('/v1beta/models/gemini-2.5-flash:generateContent')
    expect(fake.calls[0].headers['x-goog-api-key']).toBe('gkey-g')
    expect(fake.calls[0].headers.authorization).toBeUndefined()
    expect(fake.calls[0].json).toEqual({
      systemInstruction: { parts: [{ text: '你是助手' }] },
      contents: [{
        role: 'user',
        parts: [
          { text: '看图' },
          { inlineData: { mimeType: 'image/png', data: PNG.toString('base64') } },
          { inlineData: { mimeType: 'image/jpeg', data: PNG.toString('base64') } },
          { fileData: { fileUri: 'https://example.com/a.webp', mimeType: 'image/webp' } },
        ],
      }],
      generationConfig: { temperature: 0.2, maxOutputTokens: 256 },
    })
  })

  it('streams reasoning, text, tool calls with thoughtSignature, and combined output usage over SSE', async () => {
    await mount({ ais: [geminiAi('g', { models: ['gemini-3-pro-preview'] })] })
    answer = () => ({
      sse: [
        JSON.stringify({
          modelVersion: 'gemini-3-pro-preview',
          candidates: [{ content: { role: 'model', parts: [{ text: '先查一下文件', thought: true }] } }],
        }),
        JSON.stringify({
          modelVersion: 'gemini-3-pro-preview',
          candidates: [{ content: { role: 'model', parts: [{ text: '我来读取。' }] } }],
        }),
        JSON.stringify({
          modelVersion: 'gemini-3-pro-preview',
          candidates: [{
            content: {
              role: 'model',
              parts: [
                { functionCall: { id: 'fc_1', name: 'read', args: { path: 'a.ts' } }, thoughtSignature: 'sig-abc-123' },
                { functionCall: { name: 'list', args: {} } },
              ],
            },
            finishReason: 'STOP',
          }],
          usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 40, thoughtsTokenCount: 60 },
        }),
      ],
    })

    const chunks = await collect(app.ctx.ai.streamChat('读 a.ts', {
      body: { stream_options: { include_usage: true } },
    }))
    expect(fake.calls[0].path).toBe('/v1beta/models/gemini-3-pro-preview:streamGenerateContent?alt=sse')
    expect(fake.calls[0].json.stream_options).toBeUndefined()
    expect(chunks.slice(0, -1)).toEqual([
      { type: 'reasoning', text: '先查一下文件' },
      { type: 'text', text: '我来读取。' },
      { type: 'tool-call', call: { id: 'fc_1', name: 'read', arguments: '{"path":"a.ts"}', thoughtSignature: 'sig-abc-123' } },
      { type: 'tool-call', call: { id: expect.stringMatching(/^call_\w+$/), name: 'list', arguments: '{}' } },
    ])
    const done = chunks.at(-1) as Extract<StreamChunk, { type: 'done' }>
    expect(done.result).toMatchObject({
      text: '我来读取。',
      reasoning: '先查一下文件',
      model: 'gemini-3-pro-preview',
      finishReason: 'tool_calls',
      usage: { input: 100, output: 100 },
      toolCalls: [
        { id: 'fc_1', name: 'read', arguments: '{"path":"a.ts"}', thoughtSignature: 'sig-abc-123' },
        { id: expect.stringMatching(/^call_\w+$/), name: 'list', arguments: '{}' },
      ],
    })
  })

  it('supports harness multi-turn tool loops: schema sanitization, batched functionResponse, merged user turns, images, and thoughtSignature round-trip', async () => {
    await mount({ ais: [geminiAi('g', { models: ['gemini-4-neon'] })] })
    const tools: ToolSpec[] = [
      {
        name: 'plugin_list',
        description: '列出插件',
        // Exact shape harness toJsonSchema produces for Schema.object({})
        parameters: { type: 'object', properties: {}, additionalProperties: false },
      },
      {
        name: 'edit',
        description: '修改文件',
        parameters: {
          type: 'object',
          properties: {
            path: { type: 'string', description: '路径', default: 'index.ts' },
            mode: { type: 'string', enum: ['replace', 'append'] },
            retries: { type: 'integer', enum: [1, 2, 3], minimum: 1 },
            extra: { type: 'object', additionalProperties: { type: 'string' } },
          },
          required: ['path'],
          additionalProperties: false,
        },
      },
    ]

    const signedCall: ToolCall = { id: 'call_1', name: 'edit', arguments: '{"path":"a.ts","mode":"replace"}', thoughtSignature: 'real-sig-1' }
    const unsignedCall: ToolCall = { id: 'call_2', name: 'plugin_list', arguments: '{}' }
    const history: ChatMessage[] = [
      { role: 'system', content: 'System prompt' },
      // Simulates harness compaction summary followed directly by user message (consecutive user turns!)
      { role: 'user', content: '[较早对话的摘要]\n之前改过配置' },
      { role: 'user', content: '继续处理' },
      // Turn with signed Gemini function call
      { role: 'assistant', content: '好的', toolCalls: [signedCall, { id: 'call_1b', name: 'plugin_list', arguments: '{}' }] },
      { role: 'tool', toolCallId: 'call_1', content: [{ type: 'text', text: 'edited' }, { type: 'image', data: PNG }] },
      // Notice no `name` on tool message: resolved from `call_1b` above!
      { role: 'tool', toolCallId: 'call_1b', content: '["aiprovider"]' },
      // Turn migrated from a non-Gemini model (no thoughtSignature -> dummy validator bypass injected on first call)
      { role: 'assistant', content: '', toolCalls: [unsignedCall] },
      { role: 'tool', toolCallId: 'call_2', name: 'plugin_list', content: 'ok' },
    ]

    await app.ctx.ai.chat(history, { tools, toolChoice: 'required', reasoningEffort: 'high' })
    const body = fake.calls[0].json
    // Zero-arg plugin_list omits `parameters`, edit strips `additionalProperties` & `default` & non-string `enum`
    expect(body.tools).toEqual([{
      functionDeclarations: [
        { name: 'plugin_list', description: '列出插件' },
        {
          name: 'edit',
          description: '修改文件',
          parameters: {
            type: 'object',
            properties: {
              path: { type: 'string', description: '路径' },
              mode: { type: 'string', enum: ['replace', 'append'] },
              retries: { type: 'integer', minimum: 1, description: 'Allowed values: 1, 2, 3' },
              extra: { type: 'object' },
            },
            required: ['path'],
          },
        },
      ],
    }])
    expect(body.toolConfig).toEqual({ functionCallingConfig: { mode: 'ANY' } })
    expect(body.generationConfig).toEqual({ thinkingConfig: { thinkingLevel: 'HIGH', includeThoughts: true } })
    expect(body.contents).toEqual([
      {
        role: 'user',
        parts: [{ text: '[较早对话的摘要]\n之前改过配置' }, { text: '继续处理' }],
      },
      {
        role: 'model',
        parts: [
          { text: '好的' },
          { functionCall: { name: 'edit', args: { path: 'a.ts', mode: 'replace' } }, thoughtSignature: 'real-sig-1' },
          { functionCall: { name: 'plugin_list', args: {} } },
        ],
      },
      {
        role: 'user',
        parts: [
          { functionResponse: { name: 'edit', response: { result: 'edited\n[1 image(s) attached after the tool results]' } } },
          { functionResponse: { name: 'plugin_list', response: { result: '["aiprovider"]' } } },
          { text: 'Images from tool call call_1:' },
          { inlineData: { mimeType: 'image/png', data: PNG.toString('base64') } },
        ],
      },
      {
        role: 'model',
        parts: [
          { functionCall: { name: 'plugin_list', args: {} }, thoughtSignature: 'skip_thought_signature_validator' },
        ],
      },
      {
        role: 'user',
        parts: [
          { functionResponse: { name: 'plugin_list', response: { result: 'ok' } } },
        ],
      },
    ])
  })

  it('maps reasoningEffort per Gemini generation and auto-downgrades/drops rejected thinkingConfig on 400', async () => {
    await mount({ ais: [geminiAi('g', { models: ['gemini-2.5-pro', 'gemini-3-pro-preview', 'gemini-2.0-flash', 'gemini-4-neon'] })] })

    // 1. Gemini 2.5 uses thinkingBudget
    await app.ctx.ai.chat('hi', { model: 'gemini-2.5-pro', reasoningEffort: 'medium' })
    expect(fake.calls[0].json.generationConfig).toEqual({ thinkingConfig: { thinkingBudget: 8192, includeThoughts: true } })

    // 2. Gemini 2.0 omits thinkingConfig entirely
    await app.ctx.ai.chat('hi', { model: 'gemini-2.0-flash', reasoningEffort: 'medium' })
    expect(fake.calls[1].json.generationConfig).toBeUndefined()

    // 3. Gemini 4 Neon supports xhigh
    await app.ctx.ai.chat('hi', { model: 'gemini-4-neon', reasoningEffort: 'xhigh' })
    expect(fake.calls[2].json.generationConfig).toEqual({ thinkingConfig: { thinkingLevel: 'XHIGH', includeThoughts: true } })

    // 4. Model rejecting MEDIUM thinkingLevel automatically downgrades to HIGH on 400
    answer = (call) => {
      if (call.json.generationConfig?.thinkingConfig?.thinkingLevel === 'MEDIUM') {
        return { status: 400, json: { error: { code: 400, message: 'Thinking level MEDIUM is not supported for this model.', status: 'INVALID_ARGUMENT' } } }
      }
      return { json: geminiReply([{ text: '降级成功' }]) }
    }
    const downgraded = await app.ctx.ai.chat('hi', { model: 'gemini-3-pro-preview', reasoningEffort: 'medium' })
    expect(downgraded.text).toBe('降级成功')
    expect(fake.calls[3].json.generationConfig.thinkingConfig.thinkingLevel).toBe('MEDIUM')
    expect(fake.calls[4].json.generationConfig.thinkingConfig.thinkingLevel).toBe('HIGH')

    // 5. Proxy rejecting thinkingConfig altogether drops it cleanly
    answer = (call) => {
      if (call.json.generationConfig?.thinkingConfig) {
        return { status: 400, json: { error: { code: 400, message: 'Unknown name "thinkingConfig"', status: 'INVALID_ARGUMENT' } } }
      }
      return { json: geminiReply([{ text: '无思考成功' }]) }
    }
    const stripped = await app.ctx.ai.chat('hi', { model: 'gemini-3-pro-preview', reasoningEffort: 'high' })
    expect(stripped.text).toBe('无思考成功')
    expect(fake.calls.at(-1)!.json.generationConfig).toBeUndefined()
  })

  it('retries with the dummy signature when Gemini refuses the thought signatures in the history as invalid', async () => {
    await mount({ ais: [geminiAi('g', { models: ['gemini-4-hydrogen'] })] })
    // What a relay spreading requests over several Google accounts answers, the upstream error wrapped as text
    const refusal = { status: 400, json: { error: { code: 400, message: '{"error":{"code":400,"message":"Invalid thought signature.","status":"INVALID_ARGUMENT"}}', status: 'INVALID_ARGUMENT' } } }
    const signatures = (call: FakeCall) => (call.json.contents as any[]).flatMap(item => item.parts)
      .filter((part: any) => 'thoughtSignature' in part)
      .map((part: any) => [part.functionCall ? 'call' : 'text', part.thoughtSignature])
    const history: ChatMessage[] = [
      { role: 'user', content: '在吗' },
      { role: 'assistant', content: '在呢', thoughtSignature: 'stale-text-sig' },
      { role: 'user', content: '帮我改下 a.ts' },
      { role: 'assistant', content: '', toolCalls: [
        { id: 'call_1', name: 'edit', arguments: '{"path":"a.ts"}', thoughtSignature: 'stale-call-sig' },
        { id: 'call_2', name: 'plugin_list', arguments: '{}' },
      ] },
      { role: 'tool', toolCallId: 'call_1', name: 'edit', content: 'edited' },
      { role: 'tool', toolCallId: 'call_2', name: 'plugin_list', content: '[]' },
    ]
    // Only the old signatures fail to verify; a new one would
    answer = call => signatures(call).some(([, sig]) => sig.startsWith('stale-'))
      ? refusal
      : { json: geminiReply([{ text: '改好了' }]) }

    const result = await app.ctx.ai.chat(history)
    expect(result.text).toBe('改好了')
    expect(fake.calls).toHaveLength(2)
    expect(signatures(fake.calls[0])).toEqual([['text', 'stale-text-sig'], ['call', 'stale-call-sig']])
    // The signed call gets the dummy, the text loses its signature, the unsigned parallel call stays as it was
    expect(signatures(fake.calls[1])).toEqual([['call', 'skip_thought_signature_validator']])
    const parts = (fake.calls[1].json.contents as any[]).flatMap(item => item.parts)
    expect(parts.find((part: any) => part.functionCall?.name === 'plugin_list')).not.toHaveProperty('thoughtSignature')
    expect(parts.find((part: any) => part.text === '在呢')).toEqual({ text: '在呢' })

    // The next request of the session carries the same history: the refused signatures go at once, no second refusal
    const next = await app.ctx.ai.chat([...history, { role: 'assistant', content: '改好了', thoughtSignature: 'fresh-sig' }, { role: 'user', content: '谢谢' }])
    expect(next.text).toBe('改好了')
    expect(fake.calls).toHaveLength(3)
    // Only the new one, which nobody refused, is still sent
    expect(signatures(fake.calls[2])).toEqual([['call', 'skip_thought_signature_validator'], ['text', 'fresh-sig']])

    // Refused even with the dummies (already in place, the stale ones being remembered): not retried, the error comes through
    answer = () => refusal
    const before = fake.calls.length
    expect(await failure(app.ctx.ai.chat(history))).toMatchObject({ status: 400, message: expect.stringContaining('Invalid thought signature') })
    expect(fake.calls.length - before).toBe(1)
  })

  it('remembers refused signatures per AI: another AI still gets them', async () => {
    await mount({ ais: [geminiAi('relay', { models: ['gemini-4-hydrogen'] }), geminiAi('google', { models: ['gemini-4-hydrogen'] })] })
    const history: ChatMessage[] = [
      { role: 'user', content: '在吗' },
      { role: 'assistant', content: '在呢', thoughtSignature: 'google-sig' },
      { role: 'user', content: 'hi' },
    ]
    answer = call => call.headers['x-goog-api-key'] === 'gkey-relay'
      ? (JSON.stringify(call.json).includes('google-sig')
        ? { status: 400, json: { error: { code: 400, message: 'Invalid thought signature.', status: 'INVALID_ARGUMENT' } } }
        : { json: geminiReply([{ text: 'relay ok' }]) })
      : { json: geminiReply([{ text: 'google ok' }]) }
    expect((await app.ctx.ai.chat(history, { ai: 'relay' })).text).toBe('relay ok')
    expect((await app.ctx.ai.chat(history, { ai: 'relay' })).text).toBe('relay ok')
    expect((await app.ctx.ai.chat(history, { ai: 'google' })).text).toBe('google ok')
    // relay: refused, retried, then sent without it at once; google still gets it
    expect(fake.calls.map(call => JSON.stringify(call.json).includes('google-sig'))).toEqual([true, false, false, true])
  })

  it('classifies Gemini 400 API_KEY_INVALID as auth and reports promptFeedback blocks', async () => {
    await mount({ ais: [geminiAi('g')] })
    answer = () => ({
      status: 400,
      json: {
        error: {
          code: 400,
          message: 'API key not valid. Please pass a valid API key.',
          status: 'INVALID_ARGUMENT',
          details: [{ '@type': 'type.googleapis.com/google.rpc.ErrorInfo', reason: 'API_KEY_INVALID' }],
        },
      },
    })
    expect(await failure(app.ctx.ai.chat('hi'))).toMatchObject({ kind: 'auth', status: 400, code: 'API_KEY_INVALID' })

    answer = () => ({ json: { promptFeedback: { blockReason: 'SAFETY' } } })
    expect(await failure(app.ctx.ai.chat('hi'))).toMatchObject({ kind: 'response', message: expect.stringContaining('SAFETY') })
  })

  it('preserves thought_signature on Gemini OpenAI-compatible endpoints too', async () => {
    await mount({ ais: [{ name: 'g-compat', baseUrl: `${fake.url}/v1beta/openai`, apiKey: 'k', models: ['gemini-3-pro-preview'] }] })
    answer = () => ({
      json: {
        id: 'chatcmpl-g',
        model: 'gemini-3-pro-preview',
        choices: [{
          index: 0,
          message: {
            role: 'assistant',
            content: null,
            tool_calls: [{
              id: 'call_g1',
              type: 'function',
              function: { name: 'read', arguments: '{"path":"a.ts"}' },
              extra_content: { google: { thought_signature: 'openai-compat-sig' } },
            }],
          },
          finish_reason: 'tool_calls',
        }],
      },
    })
    const first = await app.ctx.ai.chat('read a.ts', { tools: [{ name: 'read', description: 'read', parameters: { type: 'object', properties: {} } }] })
    expect(first.toolCalls).toEqual([{ id: 'call_g1', name: 'read', arguments: '{"path":"a.ts"}', thoughtSignature: 'openai-compat-sig' }])

    await app.ctx.ai.chat([
      { role: 'user', content: 'read a.ts' },
      { role: 'assistant', content: '', toolCalls: first.toolCalls },
      { role: 'tool', toolCallId: 'call_g1', content: 'done' },
    ], { tools: [{ name: 'read', description: 'read', parameters: { type: 'object', properties: {} } }] })
    expect(fake.calls[1].json.messages[1].tool_calls[0].extra_content).toEqual({ google: { thought_signature: 'openai-compat-sig' } })
  })
})
