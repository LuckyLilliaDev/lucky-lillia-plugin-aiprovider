import { Schema, type Context } from '@luckylillia-dev/plugin-sdk'
import type { AiError, AiProviderService } from './provider.js'
import type { ChatMessage, ReasoningEffort } from './types.js'

// Minimal shape of harness's optional `ctx.tools` service, avoiding a hard package dependency.
interface HarnessToolContext {
  signal: AbortSignal
  progress(text: string): void
}

interface HarnessToolResult {
  content: string
  details?: unknown
  isError?: boolean
}

interface HarnessToolDefinition<A = any> {
  name: string
  description: string
  parameters: Schema<any, A>
  policy?: 'allow' | 'ask' | 'deny'
  readonly?: boolean
  timeout?: number
  preview?(args: A, call: HarnessToolContext): string | Promise<string>
  execute(args: A, call: HarnessToolContext): Promise<HarnessToolResult>
}

interface HarnessToolsService {
  register<A>(tool: HarnessToolDefinition<A>): () => void
}

const fail = (content: string): HarnessToolResult => ({ content, isError: true })

function formatTokens(n: number): string {
  const v = Math.max(0, Math.round(Number.isFinite(n) ? n : 0))
  if (v < 1_000) return String(v)
  const trim = (s: string) => s.replace(/\.00$/, '').replace(/(\.\d)0$/, '$1')
  if (v < 1_000_000) return `${trim((v / 1_000).toFixed(2))}K`
  return `${trim((v / 1_000_000).toFixed(2))}M`
}

/**
 * Registers AI delegation tools (`ai_list`, `ai_chat`) into Harness's `ctx.tools` when Harness is installed.
 * Declared as an optional dependency so aiprovider runs identically without Harness.
 */
export function registerAiTools(ctx: Context): void {
  ctx.inject(['tools' as never, 'ai' as never], (scope) => {
    const tools = ((scope as any).tools ?? scope.get('tools' as never)) as HarnessToolsService | undefined
    const provider = ((scope as any).ai ?? scope.get('ai' as never)) as AiProviderService | undefined
    if (!tools || typeof tools.register !== 'function' || !provider) return

    const add = <A>(def: HarnessToolDefinition<A>) => {
      const dispose = tools.register(def)
      scope.effect(() => () => dispose())
    }

    add({
      name: 'ai_list',
      description: '列出当前 AI 服务插件中所有已配置的 AI 服务与可用模型（不含 API Key），可用于查看能通过 ai_chat 调用哪些外部模型。',
      parameters: Schema.object({}),
      readonly: true,
      policy: 'allow',
      async execute() {
        const list = provider.list()
        if (!list.length) return { content: '当前没有配置任何 AI 服务。' }
        const defaultName = provider.defaultName()
        const lines = list.map((info) => {
          const isDefault = info.name === defaultName ? ' [默认]' : ''
          const apiType = info.apiType ?? 'openai'
          const stats = provider.stats.get(info.name)
          const statsNote = stats
            ? ` | 调用 ${stats.calls} 次${stats.failures ? `（失败 ${stats.failures}）` : ''}${stats.latency !== undefined ? `，最近延迟 ${stats.latency}ms` : ''}`
            : ''
          const modelsText = info.models.length ? info.models.join('、') : '（未配置模型）'
          return `- ${info.name}${isDefault} (${apiType})${statsNote}\n  模型：${modelsText}`
        })
        return { content: lines.join('\n') }
      },
    })

    add({
      name: 'ai_chat',
      description: '调用 AI 服务中配置的指定模型（如 Gemini、GPT、Claude、DeepSeek 等）完成提问、交叉验证、代码评审、翻译或长文本总结。先用 ai_list 查看可用的服务名和模型名。',
      parameters: Schema.object({
        prompt: Schema.string().required().min(1).max(32_000).description('发给目标模型的提问或任务内容'),
        ai: Schema.string().description('AI 服务名称（来自 ai_list，例如 Gemini、OpenAI、Claude、deepseek；省略则用默认服务）'),
        model: Schema.string().description('目标模型名称（例如 gemini-4-neon、gpt-6.2-sol；省略则用该服务的首个模型）'),
        system: Schema.string().max(8_000).description('可选：给目标模型的系统提示词 / 角色设定'),
        reasoningEffort: Schema.union([
          Schema.const('none').description('关闭思考'),
          Schema.const('low').description('低'),
          Schema.const('medium').description('中'),
          Schema.const('high').description('高'),
          Schema.const('xhigh').description('极高'),
        ]).description('可选：目标模型的思考等级（不支持的模型会自动忽略）'),
        temperature: Schema.number().min(0).max(2).description('可选：采样温度（0-2）'),
        maxTokens: Schema.natural().min(1).max(65_536).description('可选：最大输出 token 数'),
      }),
      readonly: true,
      policy: 'allow',
      timeout: 180_000,
      preview({ ai, model, prompt }) {
        const target = [ai?.trim() || '默认服务', model?.trim() || '默认模型'].join('/')
        const snippet = prompt.trim().slice(0, 100)
        return `调用模型 ${target}：\n${snippet}${prompt.trim().length > 100 ? '…' : ''}`
      },
      async execute({ prompt, ai, model, system, reasoningEffort, temperature, maxTokens }, call) {
        const text = prompt.trim()
        if (!text) return fail('prompt 不能为空')

        const serviceName = ai?.trim() || undefined
        const modelName = model?.trim() || undefined
        const label = [serviceName || provider.defaultName() || '默认服务', modelName || '默认模型'].join('/')
        call.progress(`正在调用 ${label}`)

        const messages: ChatMessage[] = []
        if (system?.trim()) messages.push({ role: 'system', content: system.trim() })
        messages.push({ role: 'user', content: text })

        try {
          const result = await provider.chat(messages, {
            ai: serviceName,
            model: modelName,
            ...reasoningEffort ? { reasoningEffort: reasoningEffort as ReasoningEffort } : {},
            ...temperature !== undefined ? { temperature } : {},
            ...maxTokens !== undefined ? { maxTokens } : {},
            signal: call.signal,
          })
          const cachePart = result.usage?.cacheRead
            ? ` / 缓存命中 ${formatTokens(result.usage.cacheRead)}${result.usage.input > 0 ? ` (${Math.round(result.usage.cacheRead / result.usage.input * 100)}%)` : ''}`
            : ''
          const usageNote = result.usage
            ? ` | 用量: 输入 ${formatTokens(result.usage.input)}${cachePart} / 输出 ${formatTokens(result.usage.output)}`
            : ''
          const header = `[${result.ai}/${result.model}${usageNote}]`
          const body = result.text.trim() || '（目标模型未返回文本内容）'
          return {
            content: `${header}\n\n${body}`,
            details: {
              ai: result.ai,
              model: result.model,
              usage: result.usage,
              finishReason: result.finishReason,
            },
          }
        } catch (error) {
          const err = error as Partial<AiError>
          const kind = err?.kind ? `（${err.kind}）` : ''
          const message = error instanceof Error ? error.message : String(error)
          return fail(`调用模型 ${label} 失败${kind}：${message}`)
        }
      },
    })
  })
}
