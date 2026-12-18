import { createServer, IncomingHttpHeaders, Server } from 'node:http'
import { AddressInfo, connect, Socket } from 'node:net'

export interface FakeCall {
  method: string
  path: string
  headers: IncomingHttpHeaders
  raw: Buffer
  /** The body parsed as JSON, when it is */
  json?: any
}

export interface FakeAnswer {
  status?: number
  json?: unknown
  /** Server-sent events: each string goes out as one `data:` line */
  sse?: string[]
  /** Milliseconds before each event */
  interval?: number
  /** Leaves the event stream open after the last event, as a stalled provider would */
  hold?: boolean
  body?: Buffer
  type?: string
  /** Milliseconds before answering */
  delay?: number
  /** Closes the connection instead of answering */
  drop?: boolean
}

/** An OpenAI-compatible API on a free local port: `answer` decides what each request gets */
export async function startFakeAi(answer: (call: FakeCall) => FakeAnswer | undefined) {
  const calls: FakeCall[] = []
  const server: Server = createServer((request, response) => {
    const chunks: Buffer[] = []
    request.on('data', chunk => chunks.push(chunk))
    request.on('end', async () => {
      const raw = Buffer.concat(chunks)
      let json: unknown
      try {
        json = raw.length ? JSON.parse(raw.toString()) : undefined
      } catch {
        json = undefined
      }
      const call: FakeCall = { method: request.method!, path: request.url!, headers: request.headers, raw, json }
      calls.push(call)
      const reply = answer(call) ?? { status: 404, json: { error: { message: `no route for ${call.path}` } } }
      if (reply.delay) await new Promise(resolve => setTimeout(resolve, reply.delay))
      if (response.destroyed) return
      if (reply.drop) {
        request.socket.destroy()
        return
      }
      if (reply.sse) {
        response.writeHead(reply.status ?? 200, { 'content-type': 'text/event-stream' })
        for (const data of reply.sse) {
          if (reply.interval) await new Promise(resolve => setTimeout(resolve, reply.interval))
          if (response.destroyed) return
          response.write(`data: ${data}\n\n`)
        }
        if (!reply.hold) response.end()
        return
      }
      if (reply.body) {
        response.writeHead(reply.status ?? 200, { 'content-type': reply.type ?? 'application/octet-stream' })
        response.end(reply.body)
        return
      }
      response.writeHead(reply.status ?? 200, { 'content-type': 'application/json' })
      response.end(JSON.stringify(reply.json ?? {}))
    })
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`
  return {
    url,
    calls,
    close: () => new Promise<void>(resolve => {
      server.closeAllConnections()
      server.close(() => resolve())
    }),
  }
}

export interface Tunnel {
  /** host:port asked for */
  target: string
  authorization?: string
}

/**
 * An HTTP proxy that tunnels CONNECT requests, as undici's ProxyAgent sends them for http and https alike. Every tunnel
 * ends at 127.0.0.1, so tests can name a host only the proxy reaches (`ai.invalid`): the address set in the builtin
 * proxy skips local ones.
 */
export async function startConnectProxy() {
  const tunnels: Tunnel[] = []
  const server = createServer((_request, response) => {
    response.writeHead(405)
    response.end()
  })
  server.on('connect', (request, client: Socket, head: Buffer) => {
    tunnels.push({ target: request.url!, authorization: request.headers['proxy-authorization'] })
    const port = Number(request.url!.split(':').pop())
    const upstream = connect(port, '127.0.0.1', () => {
      client.write('HTTP/1.1 200 Connection Established\r\n\r\n')
      if (head.length) upstream.write(head)
      upstream.pipe(client)
      client.pipe(upstream)
    })
    upstream.on('error', () => client.destroy())
    client.on('error', () => upstream.destroy())
  })
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    tunnels,
    close: () => new Promise<void>(resolve => {
      server.closeAllConnections()
      server.close(() => resolve())
    }),
  }
}

/** What /chat/completions answers with `content` as the reply */
export function completion(content: string | null, model = 'fake-model') {
  return {
    id: 'chatcmpl-1',
    model,
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 12, completion_tokens: 3 },
  }
}

export interface FakeToolCall {
  id: string
  name: string
  /** As the model writes it: need not be valid JSON */
  arguments: string
}

export interface FakeReply {
  /** null, as OpenAI answers calls only, when left out */
  content?: string | null
  /** As DeepSeek gives it, `reasoning_content` */
  reasoning?: string
  model?: string
}

/** What /chat/completions answers when the model calls tools */
export function toolCompletion(calls: FakeToolCall[], { content = null, reasoning, model = 'fake-model' }: FakeReply = {}) {
  return {
    id: 'chatcmpl-1',
    model,
    choices: [{
      index: 0,
      message: {
        role: 'assistant',
        content,
        ...reasoning === undefined ? {} : { reasoning_content: reasoning },
        tool_calls: calls.map(call => ({ id: call.id, type: 'function', function: { name: call.name, arguments: call.arguments } })),
      },
      finish_reason: 'tool_calls',
    }],
    usage: { prompt_tokens: 12, completion_tokens: 3 },
  }
}

export interface FakeStream {
  /** Each a chunk of `reasoning_content` */
  reasoning?: string[]
  /** Each a chunk of `content` */
  content?: string[]
  calls?: FakeToolCall[]
  /** Characters of the arguments in a chunk */
  size?: number
  model?: string
  /** Sends the usage after the finish, as OpenAI does with `stream_options.include_usage` */
  usage?: boolean
}

/** One streamed chunk of an answer, as the `sse` of a FakeAnswer takes it */
export function delta(fields: Record<string, unknown>, finish: string | null = null, model = 'fake-model') {
  return JSON.stringify({ id: 'chatcmpl-1', object: 'chat.completion.chunk', model, choices: [{ index: 0, delta: fields, finish_reason: finish }] })
}

/**
 * The `sse` of a streamed answer, as OpenAI sends it: the thinking and the reply a chunk per piece, then each call's
 * id and name in one chunk and its arguments `size` characters at a time, the finish, the usage and `[DONE]`
 */
export function streamed({ reasoning = [], content = [], calls = [], size = 5, model = 'fake-model', usage = true }: FakeStream = {}): string[] {
  const events = [delta({ role: 'assistant', content: '' }, null, model)]
  for (const text of reasoning) events.push(delta({ reasoning_content: text }, null, model))
  for (const text of content) events.push(delta({ content: text }, null, model))
  calls.forEach((call, index) => {
    events.push(delta({ tool_calls: [{ index, id: call.id, type: 'function', function: { name: call.name, arguments: '' } }] }, null, model))
    for (let at = 0; at < call.arguments.length; at += size) {
      events.push(delta({ tool_calls: [{ index, function: { arguments: call.arguments.slice(at, at + size) } }] }, null, model))
    }
  })
  events.push(delta({}, calls.length ? 'tool_calls' : 'stop', model))
  if (usage) events.push(JSON.stringify({ id: 'chatcmpl-1', object: 'chat.completion.chunk', model, choices: [], usage: { prompt_tokens: 12, completion_tokens: 3 } }))
  events.push('[DONE]')
  return events
}

export const PNG = Buffer.from('89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489', 'hex')
