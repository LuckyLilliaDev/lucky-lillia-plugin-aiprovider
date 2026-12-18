import { Context, Schema } from '@luckylillia-dev/plugin-sdk'
import { isOfficialAnthropicUrl, normalizeAnthropicBaseUrl } from './anthropic.js'
import { isOfficialGeminiUrl, normalizeGeminiBaseUrl } from './gemini.js'
import { AiEntry, AiError, AiProviderService, ProviderSettings, ProviderState, ReasoningPassback } from './provider.js'
import { registerAiTools } from './tools.js'
import type { ApiType } from './types.js'

export type * from './types.js'

export const name = 'aiprovider'

export interface AiConfig {
  name: string
  apiType: ApiType
  baseUrl: string
  apiKey: string
  models?: string[]
  /** @deprecated Read old settings until the model list is first saved. */
  model?: string
  proxy: boolean
  timeout: number
  tools: boolean
  sendReasoning: ReasoningPassback
  headers: Record<string, string>
  body: Record<string, unknown>
}

export interface Config {
  ais: AiConfig[]
  default: string
}

const AiSchema: Schema<AiConfig> = Schema.object({
  name: Schema.string().required().description('服务名称：供其他插件选择，设定后建议不要修改'),
  apiType: Schema.union([
    Schema.const('openai').description('OpenAI 兼容（OpenAI、DeepSeek、Ollama 等）'),
    Schema.const('gemini').description('Google Gemini 原生接口'),
    Schema.const('anthropic').description('Anthropic Claude 原生接口'),
  ]).default('openai').description('接口类型'),
  baseUrl: Schema.string().role('link').pattern(/^https?:\/\/\S+$/i).required().description(
    '接口基础地址，填到版本号为止，例如 https://api.deepseek.com/v1、https://generativelanguage.googleapis.com/v1beta 或 https://api.anthropic.com/v1',
  ),
  apiKey: Schema.string().role('secret').default('').description('API Key'),
  // Schemastery arrays normally default to []; keep absence distinct so old `model` values survive upgrades.
  models: Schema.array(Schema.string()).extra('default', undefined).description('模型列表：自动获取或手动添加，由调用插件选择'),
  model: Schema.string().hidden(),
  proxy: Schema.boolean().default(true).description('走代理：内置代理插件配置了地址时经其连接，国内直连服务可关闭'),
  timeout: Schema.natural().role('ms').default(120_000).description('请求超时时间；流式回答为相邻片段间的最长等待时间'),
  // Only a mark for the plugins choosing a service (AiInfo.tools): a model list has no place for one per model
  tools: Schema.boolean().default(true).description('支持工具调用：供其他插件（如 Harness）判断能否选用该服务'),
  sendReasoning: Schema.union([
    Schema.const('auto').description('自动：DeepSeek（按地址或模型名识别）在带工具请求中回传，其他服务不回传'),
    Schema.const('tools').description('带工具的请求中回传'),
    Schema.const('never').description('不回传'),
  ]).default('auto').description('回传思考内容：在 OpenAI 兼容接口中将历史 reasoning_content 回传给模型（DeepSeek 思考模式带工具时必需）'),
  headers: Schema.dict(Schema.string()).default({}).description('额外的请求头'),
  body: Schema.dict(Schema.any()).default({}).description('请求体附加字段，例如关闭思考可填 enable_thinking: false'),
})

export const Config: Schema<Config> = Schema.object({
  ais: Schema.array(AiSchema).default([]).description('服务列表'),
  default: Schema.string().role('ai').default('').description('默认服务：其他插件未指定时使用，留空则取列表第一项'),
})

/** Normalizes OpenAI (`/chat/completions`), Gemini (`:generateContent`), and Anthropic (`/messages`) base URLs */
export function baseUrlOf(url: string, apiType: ApiType = 'openai'): string {
  const trimmed = url.trim().replace(/\/+$/, '')
  if (apiType === 'gemini' || isOfficialGeminiUrl(trimmed) || /^https:\/\/generativelanguage\.googleapis\.com(?::443)?(?:\/(?:v1|v1beta|v1alpha)\/models\/|$)/i.test(trimmed)) {
    return normalizeGeminiBaseUrl(trimmed)
  }
  if (apiType === 'anthropic' || isOfficialAnthropicUrl(trimmed) || /^https:\/\/api\.anthropic\.com(?::443)?(?:\/v1(?:\/messages)?)?$/i.test(trimmed)) {
    return normalizeAnthropicBaseUrl(trimmed)
  }
  return trimmed.replace(/\/chat\/completions$/, '')
}

function settingsOf(ctx: Context, config: Config): ProviderSettings {
  const ais: AiEntry[] = []
  for (const ai of config.ais) {
    const name = ai.name.trim()
    if (ais.some(entry => entry.name === name)) {
      ctx.logger('aiprovider').warn(`two AI services are named ${name}, the second is left out`)
      continue
    }
    ais.push(entryOf(ai))
  }
  return { ais, default: config.default.trim() }
}

function entryOf(ai: AiConfig): AiEntry {
  const apiType: ApiType = ai.apiType === 'gemini' ? 'gemini' : ai.apiType === 'anthropic' ? 'anthropic' : 'openai'
  return {
    name: ai.name.trim(),
    apiType,
    baseUrl: baseUrlOf(ai.baseUrl, apiType),
    apiKey: ai.apiKey.trim(),
    models: [...new Set((ai.models ?? (ai.model ? [ai.model] : [])).map(model => model.trim()).filter(Boolean))],
    proxy: ai.proxy,
    timeout: ai.timeout,
    tools: ai.tools,
    sendReasoning: ai.sendReasoning,
    headers: { ...ai.headers },
    body: { ...ai.body },
  }
}

export function apply(ctx: Context, config: Config) {
  const settings: ProviderState = { current: settingsOf(ctx, config) }
  // A change of settings applies in place: restarting the service would restart every plugin using it
  ctx.on('internal/update', (next: Config) => {
    settings.current = settingsOf(ctx, next)
  })
  ctx.plugin(AiProviderService, settings)
  registerAiTools(ctx)
  ctx.inject(['webuiServer', 'ai'], (ctx) => {
    const provider = ctx.ai as AiProviderService
    ctx.webuiServer.route('/api/aiprovider', { fetch: request => handle(provider, request) })
  })
}

function draftOf(value: unknown): AiEntry {
  try {
    const draft = entryOf(AiSchema(value as AiConfig))
    if (!draft.name || !['http:', 'https:'].includes(new URL(draft.baseUrl).protocol)) throw new Error('invalid draft')
    return draft
  } catch {
    // Schema errors can contain supplied values, including keys; do not return those to the browser.
    throw new AiError('当前接口设置不完整或格式不正确，请检查名称、地址、超时和请求头', 'config')
  }
}

/** Lists saved endpoints; test and model-discovery calls use only the current form draft. */
export async function handle(provider: AiProviderService, request: Request): Promise<Response> {
  const path = new URL(request.url).pathname
  if (path === '/api/aiprovider/ais' && request.method === 'GET') {
    const ais = provider.list().map(ai => ({ ...ai, ...provider.stats.get(ai.name) }))
    return Response.json({ success: true, data: { default: provider.defaultName() ?? '', ais } })
  }
  if ((path === '/api/aiprovider/test' || path === '/api/aiprovider/models') && request.method === 'POST') {
    const payload = await request.json().catch(() => undefined)
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
      return Response.json({ success: false, message: 'draft is required' }, { status: 400 })
    }
    const { ai, draft, source, model } = payload as { ai?: unknown; draft?: unknown; source?: unknown; model?: unknown }
    const discovery = path.endsWith('/models')
    if ((!draft && (discovery || typeof ai !== 'string' || !ai))
      || (source !== undefined && typeof source !== 'string')
      || (model !== undefined && typeof model !== 'string')) {
      return Response.json({ success: false, message: 'draft, source or model is invalid' }, { status: 400 })
    }
    const started = Date.now()
    try {
      if (discovery) {
        return Response.json({ success: true, data: { models: await provider.models(draftOf(draft), source as string | undefined) } })
      }
      const result = draft
        ? await provider.test(draftOf(draft), source as string | undefined, model as string | undefined)
        : await provider.chat('只回复两个字母：OK', { ai: ai as string, model: model as string | undefined })
      return Response.json({ success: true, data: { ok: true, latency: Date.now() - started, model: result.model, text: result.text.slice(0, 200) } })
    } catch (e) {
      const error = e as AiError
      if (discovery) return Response.json({ success: false, message: error.message, kind: error.kind }, { status: error.kind === 'config' ? 400 : 502 })
      return Response.json({ success: true, data: { ok: false, latency: Date.now() - started, kind: error.kind, error: error.message } })
    }
  }
  return Response.json({ success: false, message: 'not found' }, { status: 404 })
}
