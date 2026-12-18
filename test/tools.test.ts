import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createTestApp, type TestApp } from '@luckylillia-dev/plugin-sdk/testing'
import * as Provider from '../src/index.js'
import { FakeAnswer, FakeCall, startFakeAi } from './fakeAi.js'

interface RegisteredTool {
  name: string
  readonly?: boolean
  policy?: string
  execute: (args: any, call: { signal: AbortSignal; progress: (text: string) => void }) => Promise<{ content: string; isError?: boolean; details?: any }>
}

let app: TestApp
let fake: Awaited<ReturnType<typeof startFakeAi>>
let answer: (call: FakeCall) => FakeAnswer | undefined

beforeEach(async () => {
  answer = () => ({ json: { choices: [{ message: { role: 'assistant', content: 'from openai' }, finish_reason: 'stop' }], usage: { prompt_tokens: 100, completion_tokens: 50 } } })
  fake = await startFakeAi(call => answer(call))
  app = await createTestApp()
})

afterEach(async () => {
  await app.dispose()
  await fake.close()
})

describe('aiprovider optional Harness tools (ai_list & ai_chat)', () => {
  it('registers ai_list and ai_chat when ctx.tools is provided, lists services without keys, and invokes any configured model', async () => {
    const tools = new Map<string, RegisteredTool>()
    app.ctx.provide('tools' as any, {
      register(def: RegisteredTool) {
        tools.set(def.name, def)
        return () => tools.delete(def.name)
      },
    })

    await app.ctx.plugin(Provider, {
      default: 'OpenAI',
      ais: [
        { name: 'OpenAI', apiType: 'openai', baseUrl: `${fake.url}/v1`, apiKey: 'secret-oai-key', models: ['gpt-6.2-sol'] },
        { name: 'Claude', apiType: 'anthropic', baseUrl: `${fake.url}/anthropic/v1`, apiKey: 'secret-claude-key', models: ['claude-fable-5-2'] },
      ],
    })
    await vi.waitFor(() => expect(tools.has('ai_list') && tools.has('ai_chat')).toBe(true))

    const aiList = tools.get('ai_list')!
    const aiChat = tools.get('ai_chat')!
    expect(aiList.readonly).toBe(true)
    expect(aiChat.readonly).toBe(true)

    // ai_list shows configured services and models without leaking API keys
    const listRes = await aiList.execute({}, { signal: new AbortController().signal, progress: () => {} })
    expect(listRes.isError).toBeFalsy()
    expect(listRes.content).toContain('OpenAI [默认] (openai)')
    expect(listRes.content).toContain('gpt-6.2-sol')
    expect(listRes.content).toContain('Claude (anthropic)')
    expect(listRes.content).toContain('claude-fable-5-2')
    expect(listRes.content).not.toContain('secret-oai-key')
    expect(listRes.content).not.toContain('secret-claude-key')

    // ai_chat delegates to Claude (Anthropic protocol) with system prompt and reasoningEffort
    answer = () => ({
      json: {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-fable-5-2',
        content: [{ type: 'text', text: 'Second opinion from Claude.' }],
        stop_reason: 'end_turn',
        usage: { input_tokens: 1200, output_tokens: 340 },
      },
    })
    const progress = vi.fn()
    const chatRes = await aiChat.execute(
      {
        ai: 'Claude',
        model: 'claude-fable-5-2',
        system: 'Be a strict code reviewer.',
        prompt: 'Review this function',
        reasoningEffort: 'low',
      },
      { signal: new AbortController().signal, progress },
    )

    expect(progress).toHaveBeenCalledWith('正在调用 Claude/claude-fable-5-2')
    expect(chatRes.isError).toBeFalsy()
    expect(chatRes.content).toContain('[Claude/claude-fable-5-2 | 用量: 输入 1.2K / 输出 340]')
    expect(chatRes.content).toContain('Second opinion from Claude.')
    expect(fake.calls[0].path).toBe('/anthropic/v1/messages')
    expect(fake.calls[0].json.system).toEqual([
      { type: 'text', text: 'Be a strict code reviewer.', cache_control: { type: 'ephemeral' } },
    ])
    expect(fake.calls[0].json.output_config).toEqual({ effort: 'low' })

    // Unknown service returns a clean tool error instead of throwing
    const errRes = await aiChat.execute(
      { ai: 'NoSuchAI', prompt: 'hello' },
      { signal: new AbortController().signal, progress: () => {} },
    )
    expect(errRes.isError).toBe(true)
    expect(errRes.content).toContain('NoSuchAI')
  })
})
