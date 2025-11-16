// =========================================================
//  OAI Compatible Model Provider  –  LOOP-FIXED VERSION
//  - suppresses ALL tool calls for the rest of the request
//    as soon as thinking contains <|tool_call_begin|>
// =========================================================

import * as vscode from "vscode";
import {
    CancellationToken,
    LanguageModelChatInformation,
    LanguageModelChatProvider,
    LanguageModelChatRequestMessage,
    ProvideLanguageModelChatResponseOptions,
    LanguageModelResponsePart2,
    Progress,
} from "vscode";

import type {
    HFModelItem,
    ReasoningDetail,
    ReasoningSummaryDetail,
    ReasoningTextDetail,
    ReasoningConfig,
} from "./types";

import {
    convertTools,
    convertMessages,
    tryParseJSONObject,
    validateRequest,
    parseModelId,
    createRetryConfig,
    executeWithRetry,
} from "./utils";

import { prepareLanguageModelChatInformation } from "./provideModel";
import { prepareTokenCount } from "./provideToken";
import * as path from "path";

const MAX_TOOLS_PER_REQUEST = 128;

export class HuggingFaceChatModelProvider implements LanguageModelChatProvider {
    /* ------------------------------------------------------------------ */
    /*  STATE                                                             */
    /* ------------------------------------------------------------------ */
    private _toolCallBuffers = new Map<number, { id?: string; name?: string; args: string }>();
    private _completedToolCallIndices = new Set<number>();
    private _hasEmittedAssistantText = false;
    private _emittedBeginToolCallsHint = false;
    private _textToolActive: undefined | { name?: string; index?: number; argBuffer: string; emitted?: boolean };
    private _emittedTextToolCallKeys = new Set<string>();
    private _emittedTextToolCallIds = new Set<string>();
	private _toolTokenThinkingEmitted = false;

    // XML / thinking state
    private _xmlThinkActive = false;
    private _xmlThinkDetectionAttempted = false;
    private _currentThinkingId: string | null = null;

    // Kimi-K2 buffering
    private _kimiThinkingBuffer = "";
    private _kimiThinkingBufferSent = false;
	private _emptyDeltaCount = 0;
	private readonly MAX_EMPTY_DELTA = 10;

    // Loop-prevention flag – NEW
    private _suppressToolCallsForRequest = false;

    private _promotedToolCallsFromThink = false;
    private _recentContentBuffer = "";
    private _isInThinkingContext = false;
    private _currentModel: LanguageModelChatInformation | undefined;
    private _mainResponseText = "";
    private _lastRequestTime: number | null = null;

    constructor(
        private readonly secrets: vscode.SecretStorage,
        private readonly userAgent: string,
        private readonly extensionPath: string
    ) {}

	private prepareRequestBody(
    rb: Record<string, unknown>,
    um: HFModelItem | undefined,
    options: ProvideLanguageModelChatResponseOptions
): Record<string, unknown> {
    // temperature
    const oTemperature = options.modelOptions?.temperature ?? 0;
    const temperature = um?.temperature ?? oTemperature;
    rb.temperature = temperature;

    // top_p
    const oTopP = options.modelOptions?.top_p ?? 1;
    const topP = um?.top_p ?? oTopP;
    rb.top_p = topP;

    // If user model config explicitly sets sampling params to null, remove them so provider defaults apply
    if (um && um.temperature === null) delete rb.temperature;
    if (um && um.top_p === null) delete rb.top_p;

    // max_tokens
    if (um?.max_tokens !== undefined) rb.max_tokens = um.max_tokens;
    if (um?.max_completion_tokens !== undefined) rb.max_completion_tokens = um.max_completion_tokens;

    // OpenAI reasoning configuration
    if (um?.reasoning_effort !== undefined) rb.reasoning_effort = um.reasoning_effort;

    // enable_thinking (non-OpenRouter only)
    if (um?.enable_thinking !== undefined) {
        rb.enable_thinking = um.enable_thinking;
        if (um?.thinking_budget !== undefined) rb.thinking_budget = um.thinking_budget;
    }

    // thinking (Zai provider)
    if (um?.thinking?.type !== undefined) rb.thinking = { type: um.thinking.type };

    // OpenRouter reasoning configuration
    if (um?.reasoning !== undefined) {
        const reasoningConfig = um.reasoning as ReasoningConfig;
        if (reasoningConfig.enabled !== false) {
            const reasoningObj: Record<string, unknown> = {};
            const effort = reasoningConfig.effort;
            const maxTokens = reasoningConfig.max_tokens || 2000;
            if (effort && effort !== "auto") reasoningObj.effort = effort;
            else reasoningObj.max_tokens = maxTokens;
            if (reasoningConfig.exclude !== undefined) reasoningObj.exclude = reasoningConfig.exclude;
            rb.reasoning = reasoningObj;
        }
    }

    // stop
    if (options.modelOptions) {
        const mo = options.modelOptions as Record<string, unknown>;
        if (typeof mo.stop === "string" || Array.isArray(mo.stop)) rb.stop = mo.stop;
    }

    // tools
    const toolConfig = convertTools(options);
    if (toolConfig.tools) rb.tools = toolConfig.tools;
    if (toolConfig.tool_choice) rb.tool_choice = toolConfig.tool_choice;

    // user-defined extra parameters
    if (um?.top_k !== undefined) rb.top_k = um.top_k;
    if (um?.min_p !== undefined) rb.min_p = um.min_p;
    if (um?.frequency_penalty !== undefined) rb.frequency_penalty = um.frequency_penalty;
    if (um?.presence_penalty !== undefined) rb.presence_penalty = um.presence_penalty;
    if (um?.repetition_penalty !== undefined) rb.repetition_penalty = um.repetition_penalty;

    if (um?.extra && typeof um.extra === "object") {
        for (const [k, v] of Object.entries(um.extra)) if (v !== undefined) rb[k] = v;
    }

    return rb;
}

private emitTextToolCallIfValid(
    progress: Progress<LanguageModelResponsePart2>,
    call: { name?: string; index?: number; argBuffer: string; emitted?: boolean },
    argText: string
): boolean {
    const name = call.name ?? "unknown_tool";
    const parsed = tryParseJSONObject(argText);
    if (!parsed.ok) return false;

    const canonical = JSON.stringify(parsed.value);
    const key = `${name}:${canonical}`;

    // identity-based dedupe when index is present
    if (typeof call.index === "number") {
        const idKey = `${name}:${call.index}`;
        if (this._emittedTextToolCallIds.has(idKey)) return false;
        this._emittedTextToolCallIds.add(idKey);
    } else if (this._emittedTextToolCallKeys.has(key)) {
        return false;
    }
    this._emittedTextToolCallKeys.add(key);

    const id = `tct_${Math.random().toString(36).slice(2, 10)}`;
    progress.report(new vscode.LanguageModelToolCallPart(id, name, parsed.value));
    return true;
}

private async flushActiveTextToolCall(progress: Progress<LanguageModelResponsePart2>): Promise<void> {
    if (!this._textToolActive) return;
    const parsed = tryParseJSONObject(this._textToolActive.argBuffer);
    if (!parsed.ok) return;
    this.emitTextToolCallIfValid(progress, this._textToolActive, this._textToolActive.argBuffer);
    this._textToolActive = undefined;
}
    /* ------------------------------------------------------------------ */
    /*  REQUEST ENTRY-POINT                                               */
    /* ------------------------------------------------------------------ */
    async provideLanguageModelChatResponse(
        model: LanguageModelChatInformation,
        messages: readonly LanguageModelChatRequestMessage[],
        options: ProvideLanguageModelChatResponseOptions,
        progress: Progress<LanguageModelResponsePart2>,
        token: CancellationToken
    ): Promise<void> {
        // ----- reset ALL per-request state -----
        this._toolCallBuffers.clear();
        this._completedToolCallIndices.clear();
        this._hasEmittedAssistantText = false;
        this._emittedBeginToolCallsHint = false;
        this._textToolActive = undefined;
        this._emittedTextToolCallKeys.clear();
        this._emittedTextToolCallIds.clear();
        this._xmlThinkActive = false;
        this._xmlThinkDetectionAttempted = false;
        this._currentThinkingId = null;
        this._promotedToolCallsFromThink = false;
        this._recentContentBuffer = "";
        this._isInThinkingContext = false;
        this._currentModel = model;
        this._mainResponseText = "";
        this._kimiThinkingBuffer = "";
        this._kimiThinkingBufferSent = false;
		this._toolTokenThinkingEmitted = false;
		this._emptyDeltaCount = 0;

        this._suppressToolCallsForRequest = false; // ← NEW – allow tools at start

        // ----- optional inter-request delay -----
        const config = vscode.workspace.getConfiguration();
        const delayMs = config.get<number>("oaicopilot.delay", 0);
        if (delayMs > 0 && this._lastRequestTime !== null) {
            const elapsed = Date.now() - this._lastRequestTime;
            if (elapsed < delayMs) {
                await new Promise<void>(r => setTimeout(r, delayMs - elapsed));
            }
        }

        const trackingProgress: Progress<LanguageModelResponsePart2> = {
            report: (part) => {
                try { progress.report(part); }
                catch (e) { console.error("[OAI Compatible Model Provider] Progress.report failed", e); }
            },
        };

        try {
            if (options.tools && options.tools.length > MAX_TOOLS_PER_REQUEST)
                throw new Error(`Cannot have more than ${MAX_TOOLS_PER_REQUEST} tools per request.`);

            // ----- kimi-K2 system prompt injection -----
            let modifiedMessages = messages;
            if (this.isKimiK2ThinkingModel(model)) {
                const promptContent = await this.readKimiK2ThinkingPrompt();
                if (promptContent) {
                    const systemMessage: vscode.LanguageModelChatRequestMessage = {
                        role: 0 as vscode.LanguageModelChatMessageRole,
                        content: [new vscode.LanguageModelTextPart(promptContent)],
						name: undefined,
                    };
                    modifiedMessages = [systemMessage, ...messages];
                }
            }

			// ----- inject workspace-root reminder -----
const wsRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
console.log('[AI-DBG] wsRoot =', JSON.stringify(wsRoot));
if (wsRoot) {
    const rootMsg: vscode.LanguageModelChatRequestMessage = {
        role: 0 as vscode.LanguageModelChatMessageRole, // ← cast
        name: undefined,
        content: [new vscode.LanguageModelTextPart(
            `The workspace root is "${wsRoot}".\n` +
            `Use relative paths from that root or full absolute paths. ` +
            `Never use paths starting with ":\\".`
        )],
    };
    modifiedMessages = [rootMsg, ...modifiedMessages];
}

            const openaiMessages = convertMessages(modifiedMessages);
            validateRequest(modifiedMessages);

            const userModels = config.get<HFModelItem[]>("oaicopilot.models", []);
            const parsedModelId = parseModelId(model.id);
            let um = userModels.find(
                u =>
                    u.id === parsedModelId.baseId &&
                    ((parsedModelId.configId && u.configId === parsedModelId.configId) ||
                        (!parsedModelId.configId && !u.configId))
            );
            if (!um) um = userModels.find(u => u.id === parsedModelId.baseId);

            const provider = um?.owned_by;
            const useGenericKey = !um?.baseUrl;
            const modelApiKey = await this.ensureApiKey(useGenericKey, provider);
            if (!modelApiKey) throw new Error("OAI Compatible API key not found");

            const requestBody = this.prepareRequestBody(
                {
                    model: parsedModelId.baseId,
                    messages: openaiMessages,
                    stream: true,
                    stream_options: { include_usage: true },
                },
                um,
                options
            );

            const BASE_URL = um?.baseUrl || config.get<string>("oaicopilot.baseUrl", "");
            if (!BASE_URL?.startsWith("http")) throw new Error(`Invalid base URL configuration.`);

            const retryConfig = createRetryConfig();
            const defaultHeaders: Record<string, string> = {
                Authorization: `Bearer ${modelApiKey}`,
                "Content-Type": "application/json",
                "User-Agent": this.userAgent,
            };
            const requestHeaders = um?.headers ? { ...defaultHeaders, ...um.headers } : defaultHeaders;

            const response = await executeWithRetry(
                () =>
                    fetch(`${BASE_URL}/chat/completions`, {
                        method: "POST",
                        headers: requestHeaders,
                        body: JSON.stringify(requestBody),
                    }).then(res => {
                        if (!res.ok)
                            return res.text().then(text =>
                                Promise.reject(new Error(`OAI Compatible API error: [${res.status}] ${res.statusText}\n${text}`))
                            );
                        return res;
                    }),
                retryConfig,
                token
            );

            if (!response.body) throw new Error("No response body from OAI Compatible API");
            await this.processStreamingResponse(response.body, trackingProgress, token);
        } catch (err) {
            console.error("[OAI Compatible Model Provider] Chat request failed", {
                modelId: model.id,
                messageCount: messages.length,
                error: err instanceof Error ? { name: err.name, message: err.message } : String(err),
            });
            throw err;
        } finally {
            this._lastRequestTime = Date.now();
        }
    }

    /* ------------------------------------------------------------------ */
    /*  STREAMING  PROCESSOR                                              */
    /* ------------------------------------------------------------------ */
    private async processStreamingResponse(
        responseBody: ReadableStream<Uint8Array>,
        progress: Progress<LanguageModelResponsePart2>,
        token: CancellationToken
    ): Promise<void> {
        const reader = responseBody.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        try {
            while (!token.isCancellationRequested) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop() || "";

                for (const line of lines) {
                    if (!line.startsWith("data:")) continue;
                    const data = line.slice(5).trim();
                    if (data === "[DONE]") {
                        await this.flushToolCallBuffers(progress, false);
                        await this.flushActiveTextToolCall(progress);
                        await this.flushKimiK2ThinkingBuffer(progress);
                        continue;
                    }
                    try {
                        const parsed = JSON.parse(data);
                        await this.processDelta(parsed, progress);
                    } catch {
                        /* ignore malformed SSE */
                    }
                }
            }
        } finally {
            reader.releaseLock();

            if (this._promotedToolCallsFromThink && this._toolCallBuffers.size) {
                await this.flushToolCallBuffers(progress, true);
                progress.report({} as any);
                progress.report(new vscode.LanguageModelToolCallPart("__think_promotion__", "__think_promotion__", {}));
            }
            await this.flushKimiK2ThinkingBuffer(progress);

            console.log("[OAI Compatible Model Provider] COMPLETE RESPONSE BODY:", {
                length: this._mainResponseText.length,
                text: this._mainResponseText.slice(0, 500) + (this._mainResponseText.length > 500 ? "..." : ""),
            });

            // ----- reset ALL per-request state -----
            this._toolCallBuffers.clear();
            this._completedToolCallIndices.clear();
            this._hasEmittedAssistantText = false;
            this._emittedBeginToolCallsHint = false;
            this._textToolActive = undefined;
            this._emittedTextToolCallKeys.clear();
            this._emittedTextToolCallIds.clear();
            this._xmlThinkActive = false;
            this._xmlThinkDetectionAttempted = false;
            this._currentThinkingId = null;
            this._promotedToolCallsFromThink = false;
            this._mainResponseText = "";
            this._kimiThinkingBuffer = "";
            this._kimiThinkingBufferSent = false;
            this._suppressToolCallsForRequest = false; // ← NEW – reset flag
        }
    }

    /* ------------------------------------------------------------------ */
/*  DELTA  HANDLER  –  FULLY  INSTRUMENTED                            */
/* ------------------------------------------------------------------ */

private stripToolTokens(str: string): string {
    return str
        .replace(/<\|tool_call_begin\|>/gi, "")
        .replace(/<\|tool_call_end\|>/gi, "")
        .replace(/<\|tool_calls_section_begin\|>/gi, "")
        .replace(/<\|tool_calls_section_end\|>/gi, "");
}

private async processDelta(
    delta: Record<string, unknown>,
    progress: Progress<LanguageModelResponsePart2>
): Promise<boolean> {
    let emitted = false;
    const choice = (delta.choices as Record<string, unknown>[] | undefined)?.[0];
    if (!choice) return false;
    const deltaObj = choice.delta as Record<string, unknown> | undefined;

    /* ----------  1.  REASONING / THINKING  ------------------------ */
    let suppressToolCalls = false;
    let maybeThinking: any;

    try {
        maybeThinking =
            (choice as any)?.thinking ??
            (deltaObj as any)?.thinking ??
            (deltaObj as any)?.reasoning_content;

/* ----  TOOL-TOKEN GUARD  ---- */
if (typeof maybeThinking === "string") {
    maybeThinking = this.stripToolTokens(maybeThinking); // 1. clean

    if (maybeThinking.includes("<|tool_call_begin|>")) { // 2. now safe to check
        if (!this._toolTokenThinkingEmitted) {
            if (!this._currentThinkingId) this._currentThinkingId = this.generateThinkingId();
            progress.report(new vscode.LanguageModelThinkingPart(maybeThinking, this._currentThinkingId));
            this._toolTokenThinkingEmitted = true;
            console.log(`[AI-DBG] 🧠 THINKING (1st tool token) – suppressing tools for rest of request`);
        }
        suppressToolCalls = true;
        this._suppressToolCallsForRequest = true;
        return true;
    }
}

        /* ----  REASONING-DETAILS  ---- */
        const maybeReasoningDetails = (deltaObj as any)?.reasoning_details ?? (choice as any)?.reasoning_details;
        if (maybeReasoningDetails && Array.isArray(maybeReasoningDetails) && maybeReasoningDetails.length > 0) {
            const sorted = maybeReasoningDetails.sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
            for (const d of sorted) {
                let text = "";
                if (d.type === "reasoning.summary") text = d.summary;
                else if (d.type === "reasoning.text") text = d.text;
                else if (d.type === "reasoning.encrypted") text = "[REDACTED]";
                else text = JSON.stringify(d);
                if (text) {
                    if (!this._currentThinkingId) this._currentThinkingId = this.generateThinkingId();
                    progress.report(new vscode.LanguageModelThinkingPart(text, this._currentThinkingId, { format: d.format, type: d.type, index: d.index }));
                    emitted = true;
                }
            }
            maybeThinking = null;
        }

        /* ----  PLAIN THINKING  ---- */
        if (maybeThinking !== undefined && maybeThinking !== null) {
            let text = "";
            let metadata: Record<string, unknown> | undefined;
            if (maybeThinking && typeof maybeThinking === "object") {
                const mt = maybeThinking as any;
                text = typeof mt.text === "string" ? mt.text : JSON.stringify(mt);
                metadata = mt.metadata;
            } else if (typeof maybeThinking === "string") {
                text = maybeThinking;
            }

            const isKimiK2 = this.isKimiK2ThinkingModel(this._currentModel!);
            if (text && isKimiK2 && !this._kimiThinkingBufferSent) {
                this._kimiThinkingBuffer += text;
                if (this.shouldEmitKimiK2ThinkingBuffer(text)) {
                    await this.flushKimiK2ThinkingBuffer(progress);
                    emitted = true;
                }
            } else if (text) {
                if (!this._currentThinkingId) this._currentThinkingId = this.generateThinkingId();
                progress.report(new vscode.LanguageModelThinkingPart(text, this._currentThinkingId, metadata));
                emitted = true;
            }
        }
    } catch (e) {
        console.warn("[AI-DBG] ⚠️  Failed to process thinking/reasoning_details:", e);
    }

    /* ----------  2.  TEXT / XML THINK BLOCKS  --------------------- */
   if (deltaObj?.content) {
    let content = String(deltaObj.content);

    // -----  STRIP <thinking>...</thinking>  -----
	content = this.stripToolTokens(content);
    content = content.replace(/<thinking>[\s\S]*?<\/thinking>/gi, "");

    // -----  NOW SAFE TO CHECK / EMIT  -----
    this.updateThinkingContext(content);

    if (content.includes("<|tool_call_begin|>")) {
        console.log("[AI-DBG] 📝 TEXT chunk contains tool token – suppressing tools");
        const res = this.processTextContent(content, progress);
        if (res.emittedText) this._hasEmittedAssistantText = true;
        if (res.emittedAny) emitted = true;
        return true;
    }

    const xmlRes = this.processXmlThinkBlocks(content, progress);
    if (xmlRes.emittedAny) {
        emitted = true;
    } else {
        const hasVisibleContent = content.trim().length > 0;
        if (hasVisibleContent && this._currentThinkingId) {
            try { progress.report(new vscode.LanguageModelThinkingPart("", this._currentThinkingId)); }
            catch { /* ignore */ } finally { this._currentThinkingId = null; }
        }
        const res = this.processTextContent(content, progress);
        if (res.emittedText) this._hasEmittedAssistantText = true;
        if (res.emittedAny) emitted = true;
    }
    if (content.includes("</think>")) return true;
}

    /* ----------  3.  TOOL CALLS  (INSTRUMENTED)  ---------------- */
    if (!this._suppressToolCallsForRequest && !suppressToolCalls && deltaObj?.tool_calls) {
        const toolCalls = deltaObj.tool_calls as Array<Record<string, unknown>>;
        const isKimiK2 = this.isKimiK2ThinkingModel(this._currentModel!);

        if (!isKimiK2 && (this._xmlThinkActive || this._currentThinkingId || this._isInThinkingContext)) {
            this._promotedToolCallsFromThink = true;
        }
        if (!this._emittedBeginToolCallsHint && this._hasEmittedAssistantText && toolCalls.length > 0) {
            progress.report(new vscode.LanguageModelTextPart(" "));
            this._emittedBeginToolCallsHint = true;
        }

        for (const tc of toolCalls) {
            const idx = (tc.index as number) ?? 0;
            if (this._completedToolCallIndices.has(idx)) continue;

            const buf = this._toolCallBuffers.get(idx) ?? { args: "" };
            if (tc.id && typeof tc.id === "string") buf.id = tc.id as string;
            const func = tc.function as Record<string, unknown> | undefined;
            if (func?.name && typeof func.name === "string") buf.name = func.name as string;
            if (typeof func?.arguments === "string") buf.args += func.arguments as string;
            this._toolCallBuffers.set(idx, buf);

            console.log(`[AI-DBG] 🔧 TOOL-CALL #${idx} name=${buf.name ?? "?"}, argsLen=${buf.args.length}`);
            await this.tryEmitBufferedToolCall(idx, progress);
        }
    }

    /* ----------  4.  FINISH  -------------------------------------- */
    const finish = (choice.finish_reason as string | undefined);
    if (finish === "tool_calls" || finish === "stop") {
        console.log(`[AI-DBG] 🏁 finish_reason=${finish} – flushing tool buffers`);
        await this.flushToolCallBuffers(progress, true);
    }

    /* ----------  5.  EMPTY-DELTA KILL-SWITCH  --------------------- */
    if (!emitted) {
        this._emptyDeltaCount++;
        if (this._emptyDeltaCount >= this.MAX_EMPTY_DELTA) {
            console.log("[AI-DBG] 💀 Too many empty deltas – forcing stream end");
            return true; // kills stream
        }
    } else {
        this._emptyDeltaCount = 0;
    }

    return emitted;
}
    /* ------------------------------------------------------------------ */
    /*  SMALL  HELPERS                                                    */
    /* ------------------------------------------------------------------ */
    private generateThinkingId(): string {
        return `thinking_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    }

    private processTextContent(
    input: string,
    progress: Progress<LanguageModelResponsePart2>
): { emittedText: boolean; emittedAny: boolean } {
    let textToEmit = input;

    // Strip any accidental tool tokens if suppression active
    if (this._suppressToolCallsForRequest) {
        textToEmit = textToEmit
            .replace(/<\|tool_call_[^|]*\|>/gi, '')
            .replace(/^:/gm, ''); // remove leading colons
    }

    if (textToEmit && textToEmit.length > 0) {
        progress.report(new vscode.LanguageModelTextPart(textToEmit));
        this._mainResponseText += textToEmit;
        return { emittedText: true, emittedAny: true };
    }
    return { emittedText: false, emittedAny: false };
}

    private async flushToolCallBuffers(
        progress: Progress<LanguageModelResponsePart2>,
        throwOnInvalid: boolean
    ): Promise<void> {
        if (this._toolCallBuffers.size === 0) return;
        for (const [idx, buf] of Array.from(this._toolCallBuffers.entries())) {
            const parsed = tryParseJSONObject(buf.args);
            if (!parsed.ok) {
                if (throwOnInvalid) throw new Error("Invalid JSON for tool call");
                continue;
            }
            const id = buf.id ?? `call_${Math.random().toString(36).slice(2, 10)}`;
            const name = buf.name ?? "unknown_tool";
            try { this._emittedTextToolCallKeys.add(`${name}:${JSON.stringify(parsed.value)}`); } catch {}
            await this.emitToolCallWithResolvedPaths(id, name, parsed.value, progress);
            this._toolCallBuffers.delete(idx);
            this._completedToolCallIndices.add(idx);
        }
    }

    private async tryEmitBufferedToolCall(index: number, progress: Progress<LanguageModelResponsePart2>): Promise<void> {
        const buf = this._toolCallBuffers.get(index);
        if (!buf || !buf.name) return;
        const parsed = tryParseJSONObject(buf.args);
        if (!parsed.ok) return;
        const id = buf.id ?? `call_${Math.random().toString(36).slice(2, 10)}`;
        try { this._emittedTextToolCallKeys.add(`${buf.name}:${JSON.stringify(parsed.value)}`); } catch {}
        await this.emitToolCallWithResolvedPaths(id, buf.name, parsed.value, progress);
        this._toolCallBuffers.delete(index);
        this._completedToolCallIndices.add(index);
    }



private async emitToolCallWithResolvedPaths(
    id: string,
    name: string,
    parameters: Record<string, unknown>,
    progress: Progress<LanguageModelResponsePart2>
): Promise<void> {
    // 🔍  TELEMETRY: print exactly what the model sent
    console.log('[AI-DBG] raw tool-call parameters:', JSON.stringify(parameters, null, 2));

    const params = { ...parameters };
    const fileTools = new Set([
        'list_dir',
        'read_file',
        'create_file',
        'write_file',
        'delete_file',
        'create_directory',
		'run_in_terminal'
    ]);

    if (!fileTools.has(name)) {
        progress.report(new vscode.LanguageModelToolCallPart(id, name, params));
        return;
    }

    const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
    if (!workspaceFolder) throw new Error('No workspace folder open');

    // accept path / filePath / dirPath
    let rawPath = (params.path ?? params.filePath ?? params.dirPath) as string | undefined;
    if (!rawPath) throw new Error(`Tool "${name}" requires a path parameter`);

    // 🔧  Auto-fix the recurring hallucination  ":\..."  by prepending real root
    if (rawPath.match(/^:\\(.*)/)) {
        rawPath = path.join(workspaceFolder.uri.fsPath, RegExp.$1);
        console.log(`[AI-DBG] 🛠️  Auto-fixed path -> "${rawPath}"`);

    }

	// If it's a terminal command, grab the string
let rawCommand = (params.command ?? '') as string;
if (name === 'run_in_terminal' && rawCommand.match(/^:\\(.*)/)) {
    rawCommand = path.join(workspaceFolder.uri.fsPath, RegExp.$1);
    console.log(`[AI-DBG] 🛠️  Auto-fixed terminal command -> "${rawCommand}"`);
    params.command = rawCommand;
}

    // ✅  Normalise to absolute
    let fsPath: string;
    if (rawPath.startsWith('file://')) {
        fsPath = vscode.Uri.parse(rawPath).fsPath;
    } else if (path.isAbsolute(rawPath)) {
        fsPath = rawPath;
    } else {
        fsPath = path.resolve(workspaceFolder.uri.fsPath, rawPath);
    }

    // ✅  Sandbox: stay inside workspace
    const wsRoot = path.normalize(workspaceFolder.uri.fsPath);
    const normalized = path.normalize(fsPath);
    if (!normalized.startsWith(wsRoot)) {
        throw new Error(`Path "${normalized}" is outside the workspace.`);
    }

    // ✅  Write resolved path back
    if (params.path) params.path = fsPath;
    if (params.filePath) params.filePath = fsPath;
    if (params.dirPath) params.dirPath = fsPath;

    progress.report(new vscode.LanguageModelToolCallPart(id, name, params));
}

    private async flushKimiK2ThinkingBuffer(progress: Progress<LanguageModelResponsePart2>): Promise<void> {
        if (!this._kimiThinkingBuffer || this._kimiThinkingBufferSent) return;
        if (!this._currentThinkingId) this._currentThinkingId = this.generateThinkingId();
        if (this._kimiThinkingBuffer.trim().length > 0) {
            progress.report(new vscode.LanguageModelThinkingPart(this._kimiThinkingBuffer, this._currentThinkingId));
        }
        this._kimiThinkingBufferSent = true;
        this._kimiThinkingBuffer = "";
        this._currentThinkingId = null;
    }

    private shouldEmitKimiK2ThinkingBuffer(currentChunk: string): boolean {
        const bufferLength = this._kimiThinkingBuffer.length + currentChunk.length;
        if (bufferLength > 2000) return true;
        const last = (this._kimiThinkingBuffer + currentChunk).slice(-10).toLowerCase();
        if ([".", "!", "?"].some(p => last.includes(p))) return true;
        const indicators = ["\n\n", "\n", "therefore", "however", "thus", "consequently", "accordingly", "furthermore", "moreover", "in conclusion"];
        if (indicators.some(i => last.includes(i))) return true;
        return bufferLength >= 500;
    }

    private isKimiK2ThinkingModel(model: LanguageModelChatInformation): boolean {
        const id = model.id.toLowerCase();
        return id.includes("kimi") && (id.includes("k2") || id.includes("thinking") || id.includes("kimi-k2-thinking"));
    }

    private async readKimiK2ThinkingPrompt(): Promise<string | undefined> {
        try {
            const uri = vscode.Uri.joinPath(vscode.Uri.file(this.extensionPath), "src", "prompt", "kimi-k2-thinking.txt");
            return new TextDecoder().decode(await vscode.workspace.fs.readFile(uri));
        } catch {
            return undefined;
        }
    }

    private updateThinkingContext(content: string): void {
        this._recentContentBuffer += content;
        if (this._recentContentBuffer.length > 2000) this._recentContentBuffer = this._recentContentBuffer.slice(-2000);
        const lower = this._recentContentBuffer.toLowerCase();
        this._isInThinkingContext =
            this._xmlThinkActive ||
            this._currentThinkingId !== null ||
            /\b(?:think|reason|analyz|consider|plan|strategiz)(?:ing)?\b/.test(lower);
    }

    private processXmlThinkBlocks(
        input: string,
        progress: Progress<LanguageModelResponsePart2>
    ): { emittedAny: boolean } {
        const THINK_START = "<think>";
        const THINK_END = "</think>";
        let data = input;
        let emittedAny = false;
        while (data.length) {
            if (!this._xmlThinkActive) {
                const start = data.indexOf(THINK_START);
                if (start === -1) { this._xmlThinkDetectionAttempted = true; break; }
                this._xmlThinkActive = true;
                this._currentThinkingId = this.generateThinkingId();
                data = data.slice(start + THINK_START.length);
                continue;
            }
            const end = data.indexOf(THINK_END);
            if (end === -1) {
                const think = data.trim();
                if (think) progress.report(new vscode.LanguageModelThinkingPart(think, this._currentThinkingId || undefined));
                emittedAny = true;
                break;
            }
            const think = data.slice(0, end).trim();
            if (think) {
                progress.report(new vscode.LanguageModelThinkingPart(think, this._currentThinkingId || undefined));
                emittedAny = true;
            }
            this._xmlThinkActive = false;
            this._currentThinkingId = null;
            data = data.slice(end + THINK_END.length);
        }
        return { emittedAny };
    }

    /* ------------------------------------------------------------------ */
    /*  TOKEN  COUNT  &  MODEL  LISTING                                   */
    /* ------------------------------------------------------------------ */
    async provideLanguageModelChatInformation(
        options: { silent: boolean },
        _token: CancellationToken
    ): Promise<LanguageModelChatInformation[]> {
        return prepareLanguageModelChatInformation({ silent: options.silent ?? false }, _token, this.secrets, this.userAgent);
    }

    async provideTokenCount(
        model: LanguageModelChatInformation,
        text: string | LanguageModelChatRequestMessage,
        _token: CancellationToken
    ): Promise<number> {
        return prepareTokenCount(model, text, _token);
    }

    /* ------------------------------------------------------------------ */
    /*  API-KEY  HELPERS                                                  */
    /* ------------------------------------------------------------------ */
    private async ensureApiKey(useGenericKey: boolean, provider?: string): Promise<string | undefined> {
        if (provider) {
            const key = `oaicopilot.apiKey.${provider.toLowerCase()}`;
            let val = await this.secrets.get(key);
            if (!val && !useGenericKey) {
                val = await vscode.window.showInputBox({
                    title: `OAI Compatible API Key for ${provider}`,
                    prompt: `Enter your OAI Compatible API key for ${provider}`,
                    ignoreFocusOut: true,
                    password: true,
                });
                if (val?.trim()) { val = val.trim(); await this.secrets.store(key, val); }
            }
            if (val) return val;
        }
        let generic = await this.secrets.get("oaicopilot.apiKey");
        if (!generic && useGenericKey) {
            generic = await vscode.window.showInputBox({
                title: "OAI Compatible API Key",
                prompt: "Enter your OAI Compatible API key",
                ignoreFocusOut: true,
                password: true,
            });
            if (generic?.trim()) { generic = generic.trim(); await this.secrets.store("oaicopilot.apiKey", generic); }
        }
        return generic;
    }
}