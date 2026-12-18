import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createTestApp, type TestApp } from '@luckylillia-dev/plugin-sdk/testing'
import * as Provider from '../src/index.js'
import { AiProviderService } from '../src/provider.js'
import type { AiError, ChatMessage, StreamChunk, ToolSpec } from '../src/types.js'
import { FakeAnswer, FakeCall, PNG, startFakeAi } from './fakeAi.js'

let app: TestApp
let fake: Awaited<ReturnType<typeof startFakeAi>>
let answer: (call: FakeCall) => FakeAnswer | undefined

const anthropicAi = (name: string, extra: Partial<Provider.AiConfig> = {}): Partial<Provider.AiConfig> => ({
  name,
  apiType: 'anthropic',
  baseUrl: `${fake.url}/v1`,
  apiKey: `akey-${name}`,
  models: ['claude-sonnet-4-5'],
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

function anthropicReply(content: Record<string, unknown>[], extra: Record<string, unknown> = {}) {
  return {
    id: 'msg_01',
    type: 'message',
    role: 'assistant',
    model: 'claude-sonnet-4-5',
    content,
    stop_reason: 'end_turn',
    usage: { input_tokens: 30, cache_read_input_tokens: 10, output_tokens: 12 },
    ...extra,
  }
}

beforeEach(async () => {
  answer = () => ({ json: anthropicReply([{ type: 'text', text: 'OK' }]) })
  fake = await startFakeAi(call => answer(call))
  app = await createTestApp()
})

afterEach(async () => {
  await app.dispose()
  await fake.close()
})

describe('Anthropic Messages API support', () => {
  it('recognizes official Anthropic endpoints and normalizes bare/pasted URLs', async () => {
    await mount({
      ais: [
        { name: 'bare', baseUrl: 'https://api.anthropic.com', apiKey: 'k1', models: ['claude-sonnet-4-5'] },
        { name: 'v1', baseUrl: 'https://api.anthropic.com/v1/', apiKey: 'k2', models: ['claude-opus-4-1'] },
        { name: 'pasted', baseUrl: 'https://api.anthropic.com/v1/messages', apiKey: 'k3', models: [] },
        { name: 'proxy', apiType: 'anthropic', baseUrl: `${fake.url}/v1`, apiKey: 'k4', models: ['claude-sonnet-4-5'] },
      ],
    })
    const list = app.ctx.ai.list()
    expect(list[0]).toMatchObject({ name: 'bare', provider: 'anthropic', apiType: 'anthropic' })
    expect(list[1]).toMatchObject({ name: 'v1', provider: 'anthropic', apiType: 'anthropic' })
    expect(list[2]).toMatchObject({ name: 'pasted', provider: 'anthropic', apiType: 'anthropic' })
    expect(list[3]).toMatchObject({ name: 'proxy', apiType: 'anthropic' })
    expect(list[3].provider).toBeUndefined()
    expect(Provider.baseUrlOf('https://api.anthropic.com', 'openai')).toBe('https://api.anthropic.com/v1')
    expect(Provider.baseUrlOf('https://api.anthropic.com/v1/messages', 'anthropic')).toBe('https://api.anthropic.com/v1')
  })

  it('sends x-api-key and anthropic-version, handles multimodal images, tools, and system messages in chat()', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    answer = () => ({
      json: anthropicReply(
        [
          { type: 'thinking', thinking: 'Let me check weather.', signature: 'sig_abc123' },
          { type: 'text', text: 'Checking now.' },
          { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: { city: 'Shanghai' } },
        ],
        { stop_reason: 'tool_use' },
      ),
    })

    const tools: ToolSpec[] = [{
      name: 'get_weather',
      description: 'Get weather by city',
      parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    }]
    const messages: ChatMessage[] = [
      { role: 'system', content: 'You are concise.' },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Look at this and check weather' },
          { type: 'image', data: PNG },
          { type: 'image', url: 'https://example.com/a.jpg' },
        ],
      },
    ]

    const result = await app.ctx.ai.chat(messages, {
      ai: 'claude',
      tools,
      toolChoice: 'required',
      reasoningEffort: 'medium',
      body: { stream_options: { include_usage: true } },
    })

    expect(result.text).toBe('Checking now.')
    expect(result.reasoning).toBe('Let me check weather.')
    expect(result.thoughtSignature).toBe('sig_abc123')
    expect(result.finishReason).toBe('tool_calls')
    expect(result.usage).toEqual({ input: 40, output: 12, cacheRead: 10 })
    expect(result.toolCalls).toEqual([{
      id: 'toolu_1',
      name: 'get_weather',
      arguments: JSON.stringify({ city: 'Shanghai' }),
    }])

    const call = fake.calls[0]
    expect(call.path).toBe('/v1/messages')
    expect(call.headers['x-api-key']).toBe('akey-claude')
    expect(call.headers['anthropic-version']).toBe('2023-06-01')
    expect(call.headers.authorization).toBeUndefined()
    expect(call.json.stream_options).toBeUndefined()
    expect(call.json.system).toEqual([
      { type: 'text', text: 'You are concise.', cache_control: { type: 'ephemeral' } },
    ])
    expect(call.json.tool_choice).toEqual({ type: 'any' })
    expect(call.json.thinking).toEqual({ type: 'enabled', budget_tokens: 8192 })
    expect(call.json.max_tokens).toBeGreaterThan(8192)
    expect(call.json.tools[0]).toMatchObject({
      name: 'get_weather',
      input_schema: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
      cache_control: { type: 'ephemeral' },
    })
    expect(call.json.messages[0].content).toEqual([
      { type: 'text', text: 'Look at this and check weather' },
      { type: 'image', source: { type: 'base64', media_type: 'image/png', data: Buffer.from(PNG).toString('base64') } },
      { type: 'image', source: { type: 'url', url: 'https://example.com/a.jpg' } },
    ])
  })

  it('round-trips signed thinking blocks and merges consecutive tool_result blocks into one user turn', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    const messages: ChatMessage[] = [
      { role: 'user', content: 'Run two tools' },
      {
        role: 'assistant',
        content: '',
        reasoning: 'Thinking step',
        thoughtSignature: 'sig_xyz',
        toolCalls: [
          { id: 't1', name: 'read', arguments: '{"path":"a.ts"}' },
          { id: 't2', name: 'read', arguments: '{"path":"b.ts"}' },
        ],
      },
      { role: 'tool', toolCallId: 't1', name: 'read', content: 'content A' },
      { role: 'tool', toolCallId: 't2', name: 'read', content: [{ type: 'text', text: 'content B' }, { type: 'image', data: PNG }] },
    ]
    await app.ctx.ai.chat(messages, { ai: 'claude' })

    const sent = fake.calls[0].json.messages
    expect(sent).toHaveLength(3)
    expect(sent[1]).toEqual({
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'Thinking step', signature: 'sig_xyz' },
        { type: 'tool_use', id: 't1', name: 'read', input: { path: 'a.ts' } },
        { type: 'tool_use', id: 't2', name: 'read', input: { path: 'b.ts' } },
      ],
    })
    expect(sent[2].role).toBe('user')
    expect(sent[2].content).toHaveLength(2)
    expect(sent[2].content[0]).toEqual({ type: 'tool_result', tool_use_id: 't1', content: 'content A' })
    expect(sent[2].content[1]).toMatchObject({
      type: 'tool_result',
      tool_use_id: 't2',
      content: [
        { type: 'text', text: 'content B' },
        { type: 'image', source: { type: 'base64', media_type: 'image/png' } },
      ],
    })
  })

  it('streams thinking, signature, text, and tool_use via SSE in streamChat()', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    const sseEvents = [
      { type: 'message_start', message: { id: 'msg_s1', model: 'claude-sonnet-4-5', usage: { input_tokens: 50, cache_creation_input_tokens: 5, output_tokens: 1 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Step 1. ' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 'sig_part1' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: '_part2' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Hello ' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Claude!' } },
      { type: 'content_block_stop', index: 1 },
      { type: 'content_block_start', index: 2, content_block: { type: 'tool_use', id: 'toolu_9', name: 'web_search', input: {} } },
      { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '{"query":' } },
      { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '"test"}' } },
      { type: 'content_block_stop', index: 2 },
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 24 } },
      { type: 'message_stop' },
    ]
    answer = () => ({ sse: sseEvents.map(item => JSON.stringify(item)) })

    const chunks = await collect<StreamChunk>(app.ctx.ai.streamChat('Hi', { ai: 'claude' }))
    expect(chunks.filter(c => c.type === 'reasoning').map(c => c.text).join('')).toBe('Step 1. ')
    expect(chunks.filter(c => c.type === 'text').map(c => c.text).join('')).toBe('Hello Claude!')
    expect(chunks.filter(c => c.type === 'tool-call')).toEqual([{
      type: 'tool-call',
      call: { id: 'toolu_9', name: 'web_search', arguments: '{"query":"test"}' },
    }])
    const done = chunks.at(-1) as Extract<StreamChunk, { type: 'done' }>
    expect(done.type).toBe('done')
    expect(done.result.text).toBe('Hello Claude!')
    expect(done.result.reasoning).toBe('Step 1. ')
    expect(done.result.thoughtSignature).toBe('sig_part1_part2')
    expect(done.result.finishReason).toBe('tool_calls')
    expect(done.result.usage).toEqual({ input: 55, output: 24, cacheWrite: 5 })
  })

  it('auto-drops thinking on HTTP 400 and discovers models via GET /v1/models with Anthropic headers', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    let attempts = 0
    answer = (call) => {
      if (call.method === 'GET' && call.path === '/v1/models') {
        expect(call.headers['x-api-key']).toBe('akey-claude')
        expect(call.headers['anthropic-version']).toBe('2023-06-01')
        return { json: { data: [{ id: 'claude-sonnet-4-5' }, { id: 'claude-haiku-4-5' }] } }
      }
      attempts++
      if (attempts === 1) {
        return { status: 400, json: { type: 'error', error: { type: 'invalid_request_error', message: 'thinking is not supported by this model' } } }
      }
      return { json: anthropicReply([{ type: 'text', text: 'Recovered' }]) }
    }

    const res = await app.ctx.ai.chat('hi', { ai: 'claude', reasoningEffort: 'high' })
    expect(res.text).toBe('Recovered')
    expect(attempts).toBe(2)
    expect(fake.calls[0].json.thinking).toBeDefined()
    expect(fake.calls[1].json.thinking).toBeUndefined()

    const modelsResp = await webui('POST', '/models', { draft: anthropicAi('claude') })
    expect(modelsResp.success).toBe(true)
    expect(modelsResp.data.models).toEqual(['claude-sonnet-4-5', 'claude-haiku-4-5'])
  })

  it('maps Anthropic credit-balance 400 error to quota', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    answer = () => ({
      status: 400,
      json: { type: 'error', error: { type: 'invalid_request_error', message: 'Your credit balance is too low to access the Anthropic API.' } },
    })
    const err = await failure(app.ctx.ai.chat('hi', { ai: 'claude' }))
    expect(err.kind).toBe('quota')
  })

  it('uses adaptive thinking + output_config.effort for Claude 5 / Fable models and auto-adapts on 400', async () => {
    await mount({ ais: [anthropicAi('claude', { models: ['claude-fable-5-2', 'claude-custom-next'] })] })

    // Known adaptive model sends adaptive + effort directly
    await app.ctx.ai.chat('hi', { ai: 'claude', model: 'claude-fable-5-2', reasoningEffort: 'medium' })
    expect(fake.calls[0].json.thinking).toEqual({ type: 'adaptive' })
    expect(fake.calls[0].json.output_config).toEqual({ effort: 'medium' })

    // Unknown future model that rejects thinking.type.enabled automatically retries with adaptive + effort
    let calls = 0
    answer = () => {
      calls++
      if (calls === 1) {
        return {
          status: 400,
          json: {
            type: 'error',
            error: {
              type: 'invalid_request_error',
              message: '"thinking.type.enabled" is not supported for this model. Use "thinking.type.adaptive" and "output_config.effort" to control thinking behavior.',
            },
          },
        }
      }
      return { json: anthropicReply([{ type: 'text', text: 'Adaptive OK' }]) }
    }
    const res = await app.ctx.ai.chat('hi', { ai: 'claude', model: 'claude-custom-next', reasoningEffort: 'low' })
    expect(res.text).toBe('Adaptive OK')
    expect(fake.calls[1].json.thinking).toEqual({ type: 'enabled', budget_tokens: 2048 })
    expect(fake.calls[2].json.thinking).toEqual({ type: 'adaptive' })
    expect(fake.calls[2].json.output_config).toEqual({ effort: 'low' })
  })

  it('omits thinking blocks from prior completed turns and auto-strips invalid thinking signatures on HTTP 400', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    // Earlier completed turn carries a signature from another model (e.g. Gemini) -> must NOT be sent
    const crossModelHistory: ChatMessage[] = [
      { role: 'user', content: 'First question' },
      { role: 'assistant', content: 'First answer', reasoning: 'old thought', thoughtSignature: 'gemini_sig_old' },
      { role: 'user', content: 'Second question' },
    ]
    await app.ctx.ai.chat(crossModelHistory, { ai: 'claude' })
    expect(fake.calls[0].json.messages[1]).toEqual({
      role: 'assistant',
      content: [{ type: 'text', text: 'First answer' }],
    })

    // Active tool loop with a mismatched signature -> automatically strips thinking blocks and retries on 400
    let attempts = 0
    answer = () => {
      attempts++
      if (attempts === 1) {
        return {
          status: 400,
          json: {
            type: 'error',
            error: {
              type: 'invalid_request_error',
              message: 'messages.1.content.0: Invalid signature in thinking block. The block is bound to a different conversation.',
            },
          },
        }
      }
      return { json: anthropicReply([{ type: 'text', text: 'Stripped and recovered' }]) }
    }
    const toolLoopMessages: ChatMessage[] = [
      { role: 'user', content: 'Run tool' },
      {
        role: 'assistant',
        content: '',
        reasoning: 'stale thought',
        thoughtSignature: 'stale_sig',
        toolCalls: [{ id: 't1', name: 'read', arguments: '{"path":"a.ts"}' }],
      },
      { role: 'tool', toolCallId: 't1', name: 'read', content: 'ok' },
    ]
    const res = await app.ctx.ai.chat(toolLoopMessages, { ai: 'claude' })
    expect(res.text).toBe('Stripped and recovered')
    expect(attempts).toBe(2)
    expect(fake.calls[1].json.messages[1].content[0].type).toBe('thinking')
    expect(fake.calls[2].json.messages[1].content).toEqual([
      { type: 'tool_use', id: 't1', name: 'read', input: { path: 'a.ts' } },
    ])
  })

  it('omits >10MB base64 images proactively and strips rejected images on HTTP 400 retry', async () => {
    await mount({ ais: [anthropicAi('claude')] })
    const hugeBase64 = 'A'.repeat(10 * 1024 * 1024 + 100)
    await app.ctx.ai.chat([{
      role: 'user',
      content: [
        { type: 'text', text: 'Check this huge image' },
        { type: 'image', url: `data:image/png;base64,${hugeBase64}` },
      ],
    }], { ai: 'claude' })
    expect(fake.calls[0].json.messages[0].content[1]).toMatchObject({
      type: 'text',
      text: expect.stringContaining('图片过大'),
    })

    // Also recover automatically if Anthropic rejects a smaller (e.g. >5MB) or invalid image with 400
    let attempts = 0
    answer = () => {
      attempts++
      if (attempts === 1) {
        return {
          status: 400,
          json: {
            type: 'error',
            error: {
              type: 'invalid_request_error',
              message: 'messages.0.content.1.image.source.base64: image exceeds 5 MB maximum: 6000000 bytes > 5242880 bytes',
            },
          },
        }
      }
      return { json: anthropicReply([{ type: 'text', text: 'Recovered without image' }]) }
    }
    const res = await app.ctx.ai.chat([{
      role: 'user',
      content: [{ type: 'text', text: 'Look' }, { type: 'image', data: PNG }],
    }], { ai: 'claude' })
    expect(res.text).toBe('Recovered without image')
    expect(attempts).toBe(2)
    expect(fake.calls[2].json.messages[0].content[1]).toEqual({
      type: 'text',
      text: '[图片因超出大小或格式限制已省略]',
    })
  })
})
