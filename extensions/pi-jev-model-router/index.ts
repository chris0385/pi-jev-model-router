/**
 * pi-jev-model-router — TypeSafe Jev model router for pi.
 *
 * On every user prompt: send the request to Jev (System One), get typed
 * judgments about what the work is, how hard it is, and how much capability it
 * deserves, then route the turn to the matching model tier. Code applies the
 * budget policy; Jev only judges the task.
 *
 * Commands:  /jev-router [status|quota|on|off|mode|budget|why|revert|suggest [--write]]
 *            /jev-route <text>
 * Tool:      jev_route
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { randomUUID } from "node:crypto";
import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import { stripVTControlCharacters } from "node:util";
import { Type } from "typebox";
import { apiKeyFor, configPaths, hasApiKey, loadConfig, TIERS, type JevRouterConfig, type RouteTarget } from "./config";
import { loadScores, suggestRoutes } from "./ranking";
import { CodexQuotaCache, describeQuotaStatus, quotaEligibility, quotaStatePath, quotaSummary, type QuotaEligibility } from "./quota";
import { describeZaiQuotaStatus, zaiQuotaEligibility, zaiQuotaSummary, ZaiQuotaCache } from "./zai-quota";
import { isModelUnavailable, isRateLimited, Parking } from "./recovery";
import {
  formatUsd,
  loadLedger,
  recordCost,
  recordJevUsage,
  saveLedger,
  spendSnapshot,
  type Ledger,
} from "./budget";
import { classifyRequest, type RouteAnalysis } from "./jev";
import {
  decide,
  deadlineNote,
  deadlineState,
  eligibleTarget,
  isTargetExpired,
  targetForModel,
  type TargetEligibility,
  describeKindRoutes,
  describeDecision,
  firstAvailable,
  kindCandidates,
  kindCandidatesFrom,
  lowRestrictionCompatible,
  lowRestrictionTargetForModel,
  maxTierIndex,
  tierIndex,
  tierForModel,
  type AvailableModel,
  type Decision,
} from "./router";

interface Runtime {
  config: JevRouterConfig;
  ledger: Ledger;
  models: AvailableModel[];
  lastDecision?: Decision;
  lastAnalysis?: RouteAnalysis;
  lastPrompt?: string;
  lowRestrictionPinned?: boolean;
  previousModelKey?: string;
  appliedTierIndex?: number;
  lastEntrySignature?: string;
  quota?: CodexQuotaCache;
  zaiQuota?: ZaiQuotaCache;
  routeNotes: string[];
 parking?: Parking;
 recovery?: { decision: Decision; analysis: RouteAnalysis; attempted: Set<string>; toolsRan: boolean };
 failed?: {
  messageEntryId?: string; toolResults?: unknown[];
  message?: { role?: string; provider?: string; model?: string; stopReason?: string; errorMessage?: string };
 };
 handledFailureKey?: string;
}

const ACK_PATTERN = /^(y|yes|yeah|yep|ok|okay|sure|continue|go on|go ahead|do it|proceed|nice|thanks|thank you|ty)[.!]?$/i;

/** Data rendered in the transcript for every routing decision (never sent to the LLM). */
interface DecisionEntry {
  action: "switched" | "kept" | "notified" | "skipped" | "rerouted";
  tier: string;
  model: string;
  routingProfile: "normal" | "low-restriction";
  providerRefusalRisk?: number;
  providerRefusalRiskConfidence?: number;
  kind: string;
  kindConfidence: number;
  complexity: number;
  capability: number;
  deepReasoning: number;
  demand: number;
  pressure: number;
  reason: string;
  notes: string[];
  /** Set when the router deliberately did not consult Jev for this prompt. */
  skipReason?: string;
  blocked?: boolean;
  at: number;
}

function appendEntry(data: DecisionEntry, runtime: Runtime): void {
  // `appendEntry` is optional across pi builds and forks.
  if (!api || typeof api.appendEntry !== "function") return;
  const signature = `${data.action}|${data.skipReason ?? ""}|${data.model}|${data.reason}|${data.notes.join("|")}`;
  if (runtime.lastEntrySignature === signature) return;
  runtime.lastEntrySignature = signature;
  try {
    api.appendEntry<DecisionEntry>("jev-router-decision", data);
  } catch {
    // Durable entries are a nice-to-have; never let them break routing.
  }
}

function appendLowRestrictionPin(): void {
  try {
    api?.appendEntry?.("jev-router-session-profile", { profile: "low-restriction" });
  } catch {
    // The in-memory pin still protects the current process.
  }
}

function restoredLowRestrictionPin(ctx: ExtensionContext): boolean {
  try {
    const manager = ctx.sessionManager as unknown as {
      buildContextEntries?: () => unknown[];
      getEntries?: () => unknown[];
    };
    const entries = [
      ...(manager.getEntries?.() ?? []),
      ...(manager.buildContextEntries?.() ?? []),
    ];
    return entries.some((entry) => {
      const record = entry as {
        type?: string;
        customType?: string;
        data?: { profile?: string; routingProfile?: string; action?: string };
      };
      if (record.customType === "jev-router-session-profile" || record.type === "jev-router-session-profile") {
        return record.data?.profile === "low-restriction";
      }
      if (record.customType === "jev-router-decision" || record.type === "jev-router-decision") {
        return record.data?.routingProfile === "low-restriction" &&
          (record.data.action === "kept" || record.data.action === "switched" || record.data.action === "rerouted");
      }
      return false;
    });
  } catch {
    return false;
  }
}

/** ctx.ui.notify is present in every documented mode, but forks vary. */
function notify(ctx: ExtensionContext, text: string, level: "info" | "warning" | "error" = "info"): void {
  try {
    ctx.ui?.notify?.(text, level);
  } catch {
    // Ignore UI failures.
  }
}

/** Status-bar updates are cosmetic and optional. */
function setStatus(ctx: ExtensionContext, text: string): void {
  try {
    ctx.ui?.setStatus?.("jev-router", text);
  } catch {
    // Ignore UI failures.
  }
}

/** Entry marker for a routing decision, one glyph per action. */
function actionGlyph(action: string): string {
  if (action === "switched") return "→";
  if (action === "kept") return "=";
  if (action === "notified") return "•";
  return "×";
}

/** Message from anything thrown, without assuming the thrown value is an Error. */
function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function appendDecisionEntry(
  analysis: RouteAnalysis,
  decision: Decision,
  action: DecisionEntry["action"],
  runtime: Runtime,
): void {
  const model = decision.model
    ? `${decision.model.provider}/${decision.model.id}`
    : `${decision.target.provider}/${decision.target.model}`;
  appendEntry(
    {
      action,
      tier: decision.tier,
      model,
      routingProfile: decision.routingProfile,
      providerRefusalRisk: analysis.providerRefusalRisk,
      providerRefusalRiskConfidence: analysis.providerRefusalRiskConfidence,
      kind: analysis.kind,
      kindConfidence: analysis.kindConfidence,
      complexity: analysis.complexity,
      capability: analysis.budgetIntensity,
      deepReasoning: analysis.deepReasoning,
      demand: decision.demandScore,
      pressure: decision.budgetPressure,
      reason: decision.reason,
      notes: [...decision.notes],
      at: Date.now(),
    },
    runtime,
  );
}

const SKIP_REASONS: Record<string, string> = {
  acknowledgement: "acknowledgement — staying on the current model",
  "short continuation": "short continuation — staying on the current model",
  "no route available": "no configured route is available — staying on the current model",
};

/** Log prompts that were intentionally not routed, so the behaviour is never invisible. */
function appendSkipEntry(
  skipReason: string,
  ctx: ExtensionContext,
  runtime: Runtime,
  blocked = false,
  routingProfile: "normal" | "low-restriction" = "normal",
): void {
  if (skipReason === "empty" || skipReason === "slash command") return;
  const model = currentModelKey(ctx) ?? "unknown";
  appendEntry(
    {
      action: "skipped",
      tier: runtime.appliedTierIndex === undefined ? "current" : TIERS[runtime.appliedTierIndex],
      model,
      routingProfile,
      kind: skipReason,
      kindConfidence: 0,
      complexity: 0,
      capability: 0,
      deepReasoning: 0,
      demand: 0,
      pressure: spendSnapshot(runtime.ledger, runtime.config.budget).pressure,
      reason: blocked ? "no eligible route — prompt not sent" :
        SKIP_REASONS[skipReason] ??
        `${skipReason} — staying on the current model`,
      notes: skipReason === "no route available" ? [...runtime.routeNotes] : [],
      skipReason,
      blocked,
      at: Date.now(),
    },
    runtime,
  );
}

function toAvailable(ctx: ExtensionContext): AvailableModel[] {
  try {
    const list = ctx.modelRegistry?.getAvailable?.();
    if (!Array.isArray(list)) return [];
    return list.map((model) => ({
      provider: model.provider,
      id: model.id,
      name: model.name,
      reasoning: model.reasoning,
      cost: model.cost
        ? {
            input: model.cost.input,
            output: model.cost.output,
            cacheRead: model.cost.cacheRead,
            cacheWrite: model.cost.cacheWrite,
          }
        : undefined,
    }));
  } catch {
    return [];
  }
}

function currentModelKey(ctx: ExtensionContext): string | undefined {
  return ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : undefined;
}

function historyExcerpt(ctx: ExtensionContext, turns: number): string | undefined {
  if (turns <= 0) return undefined;
  const lines: string[] = [];
  try {
    const entries = ctx.sessionManager.buildContextEntries();
    for (const entry of entries) {
      const record = entry as { type?: string; message?: { role?: string; content?: unknown } };
      if (record.type !== "message" || !record.message) continue;
      const { role, content } = record.message;
      if (role !== "user" && role !== "assistant") continue;
      const text = contentToText(content);
      if (!text) continue;
      lines.push(`${role}: ${text.length > 600 ? `${text.slice(0, 600)}…` : text}`);
    }
  } catch {
    return undefined;
  }
  // Keep the last `turns` user-facing exchanges, newest last.
  const tail = lines.slice(-(turns * 2));
  return tail.length > 0 ? tail.join("\n") : undefined;
}

function contentToText(content: unknown): string {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      const record = part as { type?: string; text?: string };
      return record.type === "text" && typeof record.text === "string" ? record.text : "";
    })
    .filter(Boolean)
    .join(" ")
    .trim();
}

function shouldSkip(text: string, config: JevRouterConfig, hasHistory: boolean): string | undefined {
  const trimmed = text.trim();
  if (!trimmed) return "empty";
  if (trimmed.startsWith("/")) return "slash command";
  if (ACK_PATTERN.test(trimmed)) return "acknowledgement";
  // Short messages in an ongoing conversation are usually continuations
  // ("do that", "what about X") and should not re-route. A short first
  // message in a fresh session is a real request and does get routed.
  if (trimmed.length < config.minPromptChars && hasHistory) return "short continuation";
  return undefined;
}

/** Status parts shared by the live line and a kept-model turn, so the ceiling and context never vanish. */
function statusParts(runtime: Runtime): string[] {
  const spend = spendSnapshot(runtime.ledger, runtime.config.budget);
  const tier = runtime.appliedTierIndex === undefined ? "on" : TIERS[runtime.appliedTierIndex];
  const parts = [`jev-router:${tier}`];
  const ceiling = runtime.config.maxTier;
  if (ceiling !== undefined && ceiling !== "xpremium") parts.push(`max ${ceiling}`);
  if (runtime.config.context) parts.push(`ctx ${runtime.config.context}`);
  if (spend.today > 0) parts.push(formatUsd(spend.today));
  if (spend.pressure > 0) parts.push(`${Math.round(spend.pressure * 100)}%`);
  if (runtime.config.mode !== "auto") parts.push(runtime.config.mode);
  return parts;
}

function statusLine(ctx: ExtensionContext, runtime: Runtime): void {
  if (!runtime.config.enabled) {
    setStatus(ctx, "jev-router:off");
    return;
  }
  setStatus(ctx, statusParts(runtime).join(" · "));
}

function lowRestrictionStatusLines(runtime: Runtime): string[] {
  const low = runtime.config.lowRestriction;
  if (!low.enabled) return [];

  const lines = [
    "low restriction:",
    "  enabled: on",
    `  session: ${runtime.lowRestrictionPinned ? "pinned" : "not pinned"}`,
    `  trigger: refusal risk >= ${low.threshold.toFixed(1)} / confidence >= ${low.minConfidence.toFixed(2)}`,
    `  unavailable: ${low.onUnavailable}`,
    `  last turn: ${runtime.lastDecision?.routingProfile ?? "none"}`,
  ];
  const risk = runtime.lastAnalysis?.providerRefusalRisk;
  const confidence = runtime.lastAnalysis?.providerRefusalRiskConfidence;
  lines.push(
    risk === undefined
      ? "  refusal risk: none"
      : `  refusal risk: ${risk.toFixed(2)}/3 (confidence ${(confidence ?? 0).toFixed(2)})`,
  );

  lines.push("  low-restriction routes:");
  for (const tier of TIERS) {
    const route = low.routes[tier];
    if (route.length === 0) {
      lines.push(tier === "xpremium"
        ? `    ${tier.padEnd(9)} (off)`
        : `  ✗ ${tier.padEnd(9)} (none configured)`);
      continue;
    }
    const pick = firstAvailable(runtime.models, route, eligibilityFor(runtime));
    const marker = pick ? "✓" : "✗";
    const label = pick
      ? `${pick.model.provider}/${pick.model.id}`
      : `${route[0].provider}/${route[0].model}`;
    const alts = route.length > 1
      ? ` (+${route.length - 1} fallback${route.length > 2 ? "s" : ""})`
      : "";
    lines.push(`  ${marker} ${tier.padEnd(9)} ${label}${alts}`);
  }

  lines.push("");
  const kindEntries = Object.entries(low.kindModels);
  lines.push(`  low-restriction kind specialists (${kindEntries.length}):`);
  if (kindEntries.length === 0) {
    lines.push("    (none configured)");
  } else {
    for (const [kind, chain] of kindEntries) {
      if (chain.length === 0) {
        lines.push(`  ✗ ${kind.padEnd(10)} (none configured)`);
        continue;
      }
      const pick = firstAvailable(runtime.models, chain, eligibilityFor(runtime));
      const marker = pick ? "✓" : "✗";
      const label = pick
        ? `${pick.model.provider}/${pick.model.id}`
        : `${chain[0].provider}/${chain[0].model}`;
      const alts = chain.length > 1
        ? ` (+${chain.length - 1} fallback${chain.length > 2 ? "s" : ""})`
        : "";
      lines.push(`  ${marker} ${kind} ${label}${alts}`);
    }
  }
  lines.push("");
  return lines;
}

function providerEligibility(target: RouteTarget, provider: string, runtime: Runtime): QuotaEligibility {
  if (provider === "openai-codex") {
    return quotaEligibility(target, provider, runtime.config.quota["openai-codex"], runtime.quota?.snapshot);
  }
  if (provider === "zai") return zaiQuotaEligibility(target, runtime.config.quota.zai, runtime.zaiQuota?.snapshot);
  return { allowed: true, notes: [] };
}

function eligibilityFor(runtime: Runtime): TargetEligibility {
  return (target, model) => {
    const key = `${model.provider}/${model.id}`;
    if (isTargetExpired(target)) {
      return { allowed: false, notes: [deadlineNote(target, key)] };
    }
    if (runtime.parking?.has(key, Date.now(), runtime.config)) {
      return { allowed: false, notes: [`${key} skipped: model temporarily parked`] };
    }
    return providerEligibility(target, model.provider, runtime);
  };
}

/** The target currently in force, resolved through the last decision when it matches. */
function currentTarget(
  ctx: ExtensionContext,
  runtime: Runtime,
): { target: RouteTarget; key: string; provider: string } | undefined {
  if (!ctx.model) return undefined;
  const model = runtime.models.find((m) => `${m.provider}/${m.id}` === currentModelKey(ctx)) ?? ctx.model;
  const target =
    runtime.lastDecision?.model?.provider === model.provider && runtime.lastDecision.model.id === model.id
      ? runtime.lastDecision.target
      : targetForModel(runtime.config, model);
  return { target, key: `${model.provider}/${model.id}`, provider: model.provider };
}

function currentQuotaAllowed(ctx: ExtensionContext, runtime: Runtime, notes: string[] = []): boolean {
  const current = currentTarget(ctx, runtime);
  if (!current) return true;
  if (isTargetExpired(current.target)) {
    const note = deadlineNote(current.target, current.key);
    if (!notes.includes(note)) notes.push(note);
    return false;
  }
  const result = providerEligibility(current.target, current.provider, runtime);
  for (const note of result.notes) if (!notes.includes(note)) notes.push(note);
  return result.allowed;
}

function formatParkDuration(parkMs: number): string {
  if (parkMs >= 60_000 && parkMs % 60_000 === 0) {
    const minutes = parkMs / 60_000;
    return minutes % 60 === 0 ? `${minutes / 60}h` : `${minutes}m`;
  }
  return `${parkMs}ms`;
}

function expiredTargetNotes(config: JevRouterConfig): string[] {
  const seen = new Set<string>();
  const notes: string[] = [];
  const check = (targets: readonly { provider: string; model: string; expiresAt?: string | number }[]) => {
    for (const target of targets) {
      if (!isTargetExpired(target)) continue;
      const key = `${target.provider}/${target.model}`;
      if (seen.has(key)) continue;
      seen.add(key);
      // An unreadable deadline is reported as such: the target is unroutable and the
      // user needs to see why, not just that it vanished from the chains.
      notes.push(
        deadlineState(target) === "invalid"
          ? `${key} has an invalid expiresAt ${String(target.expiresAt)}; it is treated as expired`
          : `${key} expired ${String(target.expiresAt)}`,
      );
    }
  };
  for (const tier of TIERS) check(config.routes[tier]);
  for (const chain of Object.values(config.kindModels)) check(chain);
  check(config.free.pool);
  return notes;
}

function aboveTierCeiling(key: string | undefined, config: JevRouterConfig): boolean {
  const tier = tierForModel(key, config);
  return tier !== undefined && tier > maxTierIndex(config);
}

/** Why the current model cannot serve this prompt, phrased for the user. */
function blockReason(key: string, target: RouteTarget | undefined): string {
  if (!target) return BLOCK_QUOTA;
  // An expired target is not a quota problem: retrying after a refresh cannot help.
  const state = deadlineState(target);
  if (state === "expired") {
    return `${key} expired ${String(target.expiresAt)} and no eligible fallback is available. Choose another model.`;
  }
  if (state === "invalid") {
    return `${key} has an invalid expiresAt ${String(target.expiresAt)}, so it is treated as expired, and no eligible fallback is available. Choose another model.`;
  }
  return BLOCK_QUOTA;
}

const BLOCK_QUOTA = "current model is quota-ineligible. Choose another model or retry after quota refresh.";

/** A failed or declined switch must not submit on an ineligible current model. */
function submissionBlocked(ctx: ExtensionContext, runtime: Runtime, notes: string[]): boolean {
  if (notes.some((note) =>
    note.includes("low-restriction profile unavailable (onUnavailable=block)") ||
    note.includes("low-restriction profile unavailable (onUnavailable=confirm): no eligible normal fallback") ||
    note.includes("low-restriction profile pinned for this session: no eligible low-restriction model"))) {
    notify(ctx, "jev-router: prompt not sent; no eligible low-restriction model is available.", "warning");
    return true;
  }
  if (aboveTierCeiling(currentModelKey(ctx), runtime.config)) {
    notify(ctx, `jev-router: prompt not sent; current model is above the tier ceiling (${runtime.config.maxTier}). Choose another model.`, "warning");
    return true;
  }
  if (currentQuotaAllowed(ctx, runtime, notes)) return false;
  const key = currentModelKey(ctx) ?? "current model";
  const reason = blockReason(key, currentTarget(ctx, runtime)?.target);
  notify(ctx, `jev-router: prompt not sent; ${reason}\n${notes.join("\n")}`, "warning");
  return true;
}

async function analyse(
  prompt: string,
  ctx: ExtensionContext,
  runtime: Runtime,
): Promise<{ analysis: RouteAnalysis; decision?: Decision } | { error: string }> {
  const config = runtime.config;
  runtime.routeNotes = [];
  if (!hasApiKey(config)) {
    return { error: `missing API key (env ${config.apiKeyEnv})` };
  }
  if (runtime.models.length === 0) runtime.models = toAvailable(ctx);
  const spend = spendSnapshot(runtime.ledger, config.budget);
  // Context size prices the cache miss a switch would cause.
  const contextTokens = ctx.getContextUsage?.()?.tokens ?? undefined;
  const activeKey = currentModelKey(ctx);

  const analysis = await classifyRequest(
    {
      prompt,
      history: historyExcerpt(ctx, config.historyTurns),
      cwd: ctx.cwd,
      activeModel: activeKey,
      contextTokens,
      spend,
    },
    config,
    apiKeyFor(config),
    ctx.signal,
  );

  if (analysis.usage) recordJevUsage(runtime.ledger, analysis.usage.input_tokens, analysis.usage.output_tokens);
  saveLedger(config.stateFile, runtime.ledger);
  const decision = decide(analysis, config, {
    models: runtime.models,
    spend,
    lowRestrictionPinned: runtime.lowRestrictionPinned,
    contextTokens,
    eligibility: eligibilityFor(runtime),
    notes: runtime.routeNotes,
    current: {
      target: runtime.lastDecision?.model && `${runtime.lastDecision.model.provider}/${runtime.lastDecision.model.id}` === activeKey ? runtime.lastDecision.target : undefined,
      index: tierForModel(activeKey, config),
      model: runtime.models.find((model) => `${model.provider}/${model.id}` === activeKey),
    },
  });
  return { analysis, decision };
}

interface ApplyResult {
  action: "switched" | "kept" | "notified" | "skipped" | "rerouted";
  message: string;
  blocked?: boolean;
}

/** Defined whenever the tier guard prompted, including acceptance. */
interface GuardOutcome {
  /** The user declined, or the timeout policy rejected. The switch is abandoned. */
  keep: boolean;
  /** The user picked a different tier, so `decision` was rewritten in place. */
  rerouted: boolean;
}

/** The model a decision currently points at, as `provider/model`. */
function decisionModelKey(decision: Decision): string {
  const provider = decision.model ? decision.model.provider : decision.target.provider;
  const model = decision.model ? decision.model.id : decision.target.model;
  return `${provider}/${model}`;
}

function profileSubmissionBlocked(decision: Decision): boolean {
  return decision.routingProfile === "low-restriction" &&
    decision.profileCompatible === false;
}

/**
 * Ask before switching into a tier listed in `confirm.tiers`.
 *
 * `Y` or Enter accepts, `N` keeps the current model, `0` forces the free pool,
 * and `1` to `5` jump straight to a tier (`TIERS[0]` is `1`). Anything else is
 * treated as a decline, so a mistyped key never spends an expensive model.
 *
 * A reroute rewrites `decision` and returns so the common switch path below
 * stays the only place that switches models.
 */
async function guardTierSwitch(
  decision: Decision,
  kind: string,
  ctx: ExtensionContext,
  runtime: Runtime,
  options: { allowPrompt?: boolean },
): Promise<GuardOutcome | undefined> {
  const { confirm } = runtime.config;
  if (options.allowPrompt === false) return undefined;
  if (!confirm.tiers.includes(decision.tier)) return undefined;
  if (typeof ctx.ui?.input !== "function") return undefined;

  const ceiling = maxTierIndex(runtime.config);
  const ladder = TIERS.slice(0, ceiling + 1).map((tier, index) => `${index + 1} ${tier}`).join("   ");
  const answer = await ctx.ui.input(
    `Jev → ${decision.tier} (${decisionModelKey(decision)})\n${decision.reason}\nY/Enter switch · N keep · 0 free · ${ladder}`,
    undefined,
    confirm.timeoutMs > 0 ? { timeout: confirm.timeoutMs } : undefined,
  );

  // `undefined` is a dismiss or a timeout; an empty string is Enter, which accepts.
  if (answer === undefined) {
    return { keep: confirm.onTimeout === "reject", rerouted: false };
  }

  const choice = answer.trim().toLowerCase();
  if (choice === "" || choice === "y" || choice === "yes") return { keep: false, rerouted: false };
  if (choice === "0") {
    const servable = decision.routingProfile !== "low-restriction" && runtime.config.free.enabled
      ? firstAvailable(runtime.models, runtime.config.free.pool, eligibilityFor(runtime), decision.notes)
      : undefined;
    if (decision.routingProfile === "low-restriction") {
      decision.notes.push("free pool unavailable in the low-restriction profile");
    }
    if (!servable) return { keep: true, rerouted: false };
    decision.model = servable.model;
    decision.target = servable.target;
    // The pool sits below `TIERS`, so record it at the cheapest rung.
    decision.tierIndex = 0;
    decision.notes.push("user forced the free pool");
    return { keep: false, rerouted: true };
  }

  if (/^[1-5]$/.test(choice)) {
    const index = Number(choice) - 1;
    if (index > ceiling) {
      decision.notes.push(`tier ${TIERS[index]} exceeds the ceiling (${TIERS[ceiling]})`);
      return { keep: true, rerouted: false };
    }
    const tier = TIERS[index];
    const chain = decision.routingProfile === "low-restriction"
      ? [
          ...kindCandidatesFrom(
            runtime.config,
            runtime.config.lowRestriction.kindModels,
            kind,
            index,
          ),
          ...runtime.config.lowRestriction.routes[tier],
        ]
      : runtime.config.routes[tier];
    const servable = firstAvailable(runtime.models, chain, eligibilityFor(runtime), decision.notes);
    if (servable) {
      decision.model = servable.model;
      decision.target = servable.target;
      decision.tier = tier;
      decision.tierIndex = tierIndex(tier);
      decision.notes.push(`user forced tier ${tier}`);
      return { keep: false, rerouted: true };
    }
  }
  return { keep: true, rerouted: false };
}

async function applyDecision(
  analysis: RouteAnalysis,
  decision: Decision,
  ctx: ExtensionContext,
  runtime: Runtime,
  options: { allowPrompt?: boolean } = {},
): Promise<ApplyResult> {
  const target = decision.model
    ? `${decision.model.provider}/${decision.model.id}`
    : `${decision.target.provider}/${decision.target.model}`;
  let headline = `Jev → ${decision.tier} (${target})`;
  let detail = `${decision.reason}${decision.notes.length ? ` · ${decision.notes.join(" · ")}` : ""}`;

  // Low-restriction failure with `onUnavailable=confirm`: ask once before using
  // the ordinary profile. A dismiss, decline, or missing dialog fails closed.
  if (decision.profileConfirmation) {
    let accepted = false;
    if (options.allowPrompt !== false && typeof ctx.ui?.input === "function") {
      const { confirm } = runtime.config;
      try {
        const answer = await ctx.ui.input(
          `Jev low-restriction unavailable → normal (${decisionModelKey(decision)})\n${decision.reason}\nY/Enter route normal · N fail`,
          undefined,
          confirm.timeoutMs > 0 ? { timeout: confirm.timeoutMs } : undefined,
        );
        accepted = answer === undefined
          ? confirm.onTimeout === "accept"
          : /^(y|yes)?$/i.test(answer.trim());
      } catch {
        accepted = false;
      }
    } else {
      decision.notes.push("low-restriction normal fallback confirmation unavailable");
    }
    if (!accepted) {
      decision.notes.push("low-restriction normal fallback declined");
      notify(ctx, "jev-router: prompt not sent; low-restriction normal fallback was not confirmed.", "warning");
      appendDecisionEntry(analysis, decision, "skipped", runtime);
      return { action: "skipped", message: "low-restriction fallback not confirmed", blocked: true };
    }
    decision.notes.push("user approved normal fallback");
    decision.profileConfirmation = false;
  }

  const currentKey = currentModelKey(ctx);
  const targetKey = decision.model ? `${decision.model.provider}/${decision.model.id}` : undefined;
  const keepCurrent =
    decision.held === true ||
    (runtime.config.stickiness &&
      decision.profileCompatible !== false &&
      targetKey !== undefined &&
      currentKey === targetKey &&
      // A ceiling can make the current model unreachable; do not keep it.
      decision.tierIndex <= maxTierIndex(runtime.config));

  if (keepCurrent) {
    if (!eligibleTarget(decision.target, decision.model!, eligibilityFor(runtime), decision.notes)) {
      const blocked = submissionBlocked(ctx, runtime, decision.notes);
      appendDecisionEntry(analysis, decision, "skipped", runtime);
      return { action: "skipped", message: "current model is quota-ineligible", blocked };
    }
    if (decision.notes.some((note) => note.includes("codex"))) notify(ctx, decision.notes.join("\n"), "warning");
    runtime.appliedTierIndex = decision.tierIndex;
    runtime.lastDecision = decision;
    runtime.lastAnalysis = analysis;
    if (decision.routingProfile === "low-restriction" && !runtime.lowRestrictionPinned) {
      runtime.lowRestrictionPinned = true;
      appendLowRestrictionPin();
    }
    setStatus(ctx, `${statusParts(runtime).join(" · ")} ✓`);
    appendDecisionEntry(analysis, decision, "kept", runtime);
    return { action: "kept", message: `${headline} — already active` };
  }

  if (runtime.config.mode === "notify") {
    notify(ctx, `${headline}\n${detail}`, "info");
    appendDecisionEntry(analysis, decision, "notified", runtime);
    const blocked = profileSubmissionBlocked(decision) ||
      submissionBlocked(ctx, runtime, decision.notes);
    if (blocked && decision.routingProfile === "low-restriction") {
      notify(ctx, "jev-router: prompt not sent; current model is outside the low-restriction profile.", "warning");
    }
    return { action: "notified", message: `${headline} (notify only)`, blocked };
  }

  // An expensive-tier approval gate, independent of `mode`. It runs before the
  // `confirm` select so a guarded tier asks once, not twice.
  const guard = await guardTierSwitch(decision, analysis.kind, ctx, runtime, options);
  if (guard?.keep) {
    const blocked = profileSubmissionBlocked(decision) ||
      submissionBlocked(ctx, runtime, decision.notes);
    if (!blocked && decision.notes.length) notify(ctx, decision.notes.join("\n"), "warning");
    appendDecisionEntry(analysis, decision, "skipped", runtime);
    return { action: "skipped", message: "kept current model", blocked };
  }
  if (guard?.rerouted) {
    // The target moved after the headline was built, so rebuild it for the notice.
    headline = `Jev → ${decision.tier} (${decisionModelKey(decision)})`;
    detail = `${decision.reason}${decision.notes.length ? ` · ${decision.notes.join(" · ")}` : ""}`;
  }

  // Confirm mode needs a working select prompt; otherwise fall through to auto-switch.
  if (
    runtime.config.mode === "confirm" &&
    guard === undefined &&
    options.allowPrompt !== false &&
    typeof ctx.ui?.select === "function"
  ) {
    // `TIERS[decision.tierIndex - 1]` is undefined at `quick`, so the cheaper rung is
    // offered only when there is one. It was previously clamped to `quick`, which
    // rendered "Use quick" twice on an already-cheap turn.
    const cheaper = TIERS[decision.tierIndex - 1];
    const cheaperChain = cheaper
      ? decision.routingProfile === "low-restriction"
        ? [
            ...kindCandidatesFrom(
              runtime.config,
              runtime.config.lowRestriction.kindModels,
              analysis.kind,
              tierIndex(cheaper),
            ),
            ...runtime.config.lowRestriction.routes[cheaper],
          ]
        : runtime.config.routes[cheaper]
      : [];
    const servable = cheaper ? firstAvailable(runtime.models, cheaperChain, eligibilityFor(runtime), decision.notes) : undefined;
    const options_ = [`Use ${decision.tier} — ${target}`];
    if (cheaper && servable) {
      options_.push(`Use ${cheaper} — ${servable.target.provider}/${servable.target.model}`);
    }
    options_.push(`Keep ${currentModelKey(ctx) ?? "current model"}`);
    const choice = await ctx.ui.select(`Jev suggests ${decision.tier}\n${detail}`, options_);
    if (!choice || choice.startsWith("Keep")) {
      const blocked = profileSubmissionBlocked(decision) ||
        submissionBlocked(ctx, runtime, decision.notes);
      if (!blocked && decision.notes.some((note) => note.includes("codex"))) notify(ctx, decision.notes.join("\n"), "warning");
      appendDecisionEntry(analysis, decision, "skipped", runtime);
      return { action: "skipped", message: "kept current model", blocked };
    }
    if (cheaper && servable && choice.startsWith(`Use ${cheaper}`)) {
      decision.model = servable.model;
      decision.target = servable.target;
      decision.tier = cheaper;
      decision.tierIndex = tierIndex(cheaper);
    }
  }

  const model =
    decision.model && typeof ctx.modelRegistry?.find === "function"
      ? ctx.modelRegistry.find(decision.model.provider, decision.model.id)
      : undefined;
  if (!model) {
    appendDecisionEntry(analysis, decision, "skipped", runtime);
    return {
      action: "skipped",
      message: `${headline} — model not available in this build`,
      blocked: profileSubmissionBlocked(decision) || submissionBlocked(ctx, runtime, decision.notes),
    };
  }

  if (!eligibleTarget(decision.target, model, eligibilityFor(runtime), decision.notes)) {
    const blocked = submissionBlocked(ctx, runtime, decision.notes);
    notify(ctx, `jev-router: selected model is quota-ineligible\n${decision.notes.join("\n")}`, "warning");
    appendDecisionEntry(analysis, decision, "skipped", runtime);
    return { action: "skipped", message: "selected model is quota-ineligible", blocked };
  }

  // Selection (including overrides) may have changed the target or added quota notes.
  headline = `Jev → ${decision.tier} (${decisionModelKey(decision)})`;
  detail = `${decision.reason}${decision.notes.length ? ` · ${decision.notes.join(" · ")}` : ""}`;
  const previous = currentModelKey(ctx);
  const ok = await switchModel(model);
  if (!ok) {
    appendDecisionEntry(analysis, decision, "skipped", runtime);
    return {
      action: "skipped",
      message: `${headline} — no auth configured for provider`,
      blocked: profileSubmissionBlocked(decision) || submissionBlocked(ctx, runtime, decision.notes),
    };
  }

  if (previous && previous !== `${model.provider}/${model.id}`) runtime.previousModelKey = previous;
  if (decision.target.thinkingLevel) {
    setThinking(decision.target.thinkingLevel);
  }

  runtime.appliedTierIndex = decision.tierIndex;
  runtime.lastDecision = decision;
  runtime.lastAnalysis = analysis;
  if (decision.routingProfile === "low-restriction" && !runtime.lowRestrictionPinned) {
    runtime.lowRestrictionPinned = true;
    appendLowRestrictionPin();
  }
  statusLine(ctx, runtime);
  notify(ctx, `${headline}\n${detail}`, "info");
  appendDecisionEntry(analysis, decision, guard?.rerouted ? "rerouted" : "switched", runtime);
  return { action: guard?.rerouted ? "rerouted" : "switched", message: `${headline}` };
}

// The ExtensionAPI instance for the running session, captured at load time.
// Only used for session-level model/thinking changes.
let api: ExtensionAPI | undefined;

async function switchModel(model: unknown): Promise<boolean> {
  if (!api || typeof api.setModel !== "function") return false;
  try {
    return await api.setModel(model as never);
  } catch {
    return false;
  }
}

function setThinking(level: string): void {
  if (!api || typeof api.setThinkingLevel !== "function") return;
  try {
    api.setThinkingLevel(level as never);
  } catch {
    // Clamping is model-specific; ignore unsupported levels.
  }
}

function formatAnalysis(analysis: RouteAnalysis): string {
  const probs = Object.entries(analysis.kindProbabilities)
    .sort((a, b) => b[1] - a[1])
    .map(([kind, p]) => `${kind} ${(p * 100).toFixed(0)}%`)
    .join(", ");
  const lines = [
    `kind: ${analysis.kind} (confidence ${analysis.kindConfidence.toFixed(2)})`,
    `      ${probs}`,
    `complexity: ${analysis.complexity.toFixed(2)}/3 (conf ${analysis.complexityConfidence.toFixed(2)})`,
    `capability deserved: ${analysis.budgetIntensity.toFixed(2)}/3 (conf ${analysis.budgetIntensityConfidence.toFixed(2)})`,
    `deep reasoning: ${(analysis.deepReasoning * 100).toFixed(0)}%`,
  ];
  if (analysis.providerRefusalRisk !== undefined || analysis.providerRefusalRiskConfidence !== undefined) {
    lines.push(
      `provider refusal risk: ${(analysis.providerRefusalRisk ?? 0).toFixed(2)}/3 ` +
      `(conf ${(analysis.providerRefusalRiskConfidence ?? 0).toFixed(2)})`,
    );
  }
  lines.push(
    `jev latency: ${analysis.latencyMs}ms`,
  );
  return lines.join("\n");
}

export default async function jevRouterExtension(pi: ExtensionAPI): Promise<void> {
  api = pi;

  const runtime: Runtime = {
    config: loadConfig(),
    ledger: loadLedger(loadConfig().stateFile),
    models: [],
    routeNotes: [],
  };

  // Not every pi build/fork exposes the full ExtensionAPI surface. Detect the
  // optional capabilities once so their absence degrades instead of failing install.
  const hasCommands = typeof pi.registerCommand === "function";
  const hasTools = typeof pi.registerTool === "function";

  // Pi and downstream hosts can consume rendered rows without loading a TUI package.
  pi.registerEntryRenderer?.<DecisionEntry>("jev-router-decision", (entry, { expanded }, theme) => {
    const data = entry.data;
    const rows: string[] = [];
    let title = "jev-router: no decision data";
    if (data) {
      title = data.skipReason
        ? "jev-router · not routed"
        : `jev-router ${actionGlyph(data.action)} ${data.tier}  ${data.model}`;
      if (data.routingProfile === "low-restriction") title += " · low-restriction";
      rows.push(data.reason);
      if (data.skipReason) {
        rows.push(data.blocked ? "prompt not sent" : `using ${data.model}`);
      } else {
        for (const note of data.notes) rows.push(`· ${note}`);
        if (expanded) {
          rows.push(
            `kind ${data.kind} (conf ${data.kindConfidence.toFixed(2)}) · ` +
            `complexity ${data.complexity.toFixed(2)}/3 · capability ${data.capability.toFixed(2)}/3 · ` +
            `deep reasoning ${(data.deepReasoning * 100).toFixed(0)}% · demand ${data.demand.toFixed(2)}` +
            (data.pressure > 0 ? ` · budget ${(data.pressure * 100).toFixed(0)}% of cap` : ""),
          );
          if (data.providerRefusalRisk !== undefined) {
            rows.push(
              `provider refusal risk ${data.providerRefusalRisk.toFixed(2)}/3 ` +
              `(conf ${(data.providerRefusalRiskConfidence ?? 0).toFixed(2)})`,
            );
          }
        }
      }
    }
    return {
      render(width) {
        if (width < 1) return [];
        const lines: string[] = [];
        const append = (text: string, color: "accent" | "dim") => {
          for (const line of stripVTControlCharacters(text).split("\n")) {
            let start = 0;
            let end = 0;
            let cells = 0;
            const clean = line.replace(/\p{Control}/gu, " ");
            // shortcut: non-ASCII code points reserve two cells; use an exact width API if hosts share one.
            for (const char of clean) {
              const size = char < "\x7f" ? 1 : 2;
              if (cells + size > width) {
                if (end > start) lines.push(theme.fg(color, clean.slice(start, end)));
                start = end;
                cells = 0;
              }
              end += char.length;
              if (size > width) start = end;
              else cells += size;
            }
            if (end > start || !clean) lines.push(theme.fg(color, clean.slice(start, end)));
          }
        };
        append(title, "accent");
        for (const row of rows) append(row, "dim");
        return lines;
      },
      invalidate() { },
    };
  });

  pi.on("session_start", async (_event, ctx) => {
    runtime.config = loadConfig(ctx.cwd);
    runtime.ledger = loadLedger(runtime.config.stateFile);
    runtime.models = toAvailable(ctx);
    runtime.lowRestrictionPinned =
      runtime.config.lowRestriction.enabled && restoredLowRestrictionPin(ctx);
  runtime.parking = new Parking(`${runtime.config.stateFile}.recovery.json`);
  runtime.recovery = undefined;
  runtime.handledFailureKey = undefined;
    runtime.quota?.stop();
    runtime.quota = undefined;
    const quotaConfig = runtime.config.quota["openai-codex"];
    if (quotaConfig?.enabled) {
   runtime.quota = new CodexQuotaCache(
    quotaConfig,
    async () => ctx.modelRegistry?.getApiKeyForProvider?.("openai-codex"),
    globalThis.fetch,
    Date.now,
    { stateFile: quotaStatePath(runtime.config.stateFile) },
   );
      runtime.quota.start();
      await runtime.quota.ready;
    }
    runtime.zaiQuota?.stop();
    runtime.zaiQuota = undefined;
    const zaiQuotaConfig = runtime.config.quota.zai;
    if (zaiQuotaConfig?.enabled) {
      runtime.zaiQuota = new ZaiQuotaCache(
        zaiQuotaConfig,
        async () => ctx.modelRegistry?.getApiKeyForProvider?.("zai"),
      );
      runtime.zaiQuota.start();
      await runtime.zaiQuota.ready;
    }
    runtime.appliedTierIndex = tierForModel(currentModelKey(ctx), runtime.config);
    statusLine(ctx, runtime);
    if (runtime.config.enabled && !hasApiKey(runtime.config)) {
      notify(ctx, 
        `pi-jev-model-router: no API key. Set ${runtime.config.apiKeyEnv} or add "apiKey" to ~/.pi/agent/pi-jev-model-router.json.`,
        "warning",
      );
    }
    if (runtime.config.enabled && !runtime.config.useDefaultModels) {
      const emptyTiers = TIERS.filter((tier) => tier !== "xpremium" && runtime.config.routes[tier].length === 0);
      if (emptyTiers.length > 0) {
        notify(
          ctx,
          `pi-jev-model-router: useDefaultModels is off and no models are configured for: ${emptyTiers.join(", ")}. Routing will skip those tiers.`,
          "warning",
        );
      }
    }
    if (runtime.config.warnings?.length) {
      notify(ctx, `pi-jev-model-router: ${runtime.config.warnings.join(" ")}`, "warning");
    }
  });

  pi.on("session_shutdown", async () => {
    runtime.quota?.stop();
    runtime.zaiQuota?.stop();
    saveLedger(runtime.config.stateFile, runtime.ledger);
  });

  pi.on("model_select", async (_event, ctx) => {
    runtime.models = toAvailable(ctx);
    runtime.appliedTierIndex = tierForModel(currentModelKey(ctx), runtime.config);
    statusLine(ctx, runtime);
  });

  // Spend accounting: every assistant message carries its computed cost.
  pi.on("message_end", async (event) => {
    const message = event.message as {
      role?: string;
      provider?: string;
      model?: string;
      usage?: { cost?: { total?: number } };
    };
    if (message.role !== "assistant") return;
    const cost = message.usage?.cost?.total;
    const key = message.provider && message.model ? `${message.provider}/${message.model}` : "unknown";
    if (typeof cost === "number" && cost > 0) {
      recordCost(runtime.ledger, key, cost);
      saveLedger(runtime.config.stateFile, runtime.ledger);
    }
  });
 pi.on("tool_execution_start", async () => {
  if (runtime.recovery) runtime.recovery.toolsRan = true;
 });
 pi.on("agent_settled", async () => { runtime.recovery = undefined; runtime.failed = undefined; runtime.handledFailureKey = undefined; });
 pi.on("turn_end", async (event) => {
  // SAFETY: the host emits a wider event than the narrow failure record kept here. Only
  // `outcome` and `message` are read, and both arrive on this event.
  runtime.failed = event as unknown as Runtime["failed"];
  const message = event.message;
  if (event.outcome === "completed" && message.role === "assistant") {
   runtime.parking?.clearStrikes(`${message.provider}/${message.model}`);
  }
 });
 pi.on("agent_before_settle", async (event, ctx) => {
  // Failed requests can bypass finishTurn; act only at the final actionable boundary.
  // SAFETY: merging the last recorded failure with this event yields the fields read
  // below (`message`, `messageEntryId`, `entries`, `context`), and each is guarded.
  const boundary = { ...runtime.failed, ...event } as unknown as NonNullable<Runtime["failed"]> & {
   entries?: unknown[]; context?: { canContinue?: boolean };
  };
  const message = boundary.message;
  if (!runtime.config.enabled || message?.role !== "assistant" || message.stopReason !== "error" ||
   !message.provider || !message.model) return;
  const failedKey = `${message.provider}/${message.model}`;
  const errorText = message.errorMessage ?? "";
  const withdrawn = runtime.config.recovery.enabled && isModelUnavailable(errorText, message.model);
  const rateLimited = runtime.config.rateLimit.enabled && isRateLimited(errorText);
  if (!withdrawn && !rateLimited) return;
  if (runtime.handledFailureKey === failedKey) return;
  runtime.handledFailureKey = failedKey;

  let duration: string;
  if (rateLimited) {
    const appliedMs = runtime.parking?.rateLimit(failedKey, runtime.config.rateLimit.parkMs);
    if (appliedMs === undefined) {
     notify(ctx, "jev-router: model parked in memory, but recovery state could not be saved", "warning");
    }
    duration = formatParkDuration(appliedMs ?? runtime.config.rateLimit.parkMs);
  } else {
    if (!runtime.parking?.park(failedKey, runtime.config.recovery.parkMs)) {
     notify(ctx, "jev-router: model parked in memory, but recovery state could not be saved", "warning");
    }
    duration = formatParkDuration(runtime.config.recovery.parkMs);
  }

  const state = runtime.recovery;
  if (!state || typeof boundary.messageEntryId !== "string" || !Array.isArray(boundary.entries) ||
   !boundary.context || state.toolsRan || boundary.toolResults?.length ||
   !runtime.lastDecision || decisionModelKey(runtime.lastDecision) !== failedKey) {
   if (rateLimited) notify(ctx, `jev-router: ${failedKey} rate-limited; parked ${duration}; no safe reroute at this boundary`, "warning");
   return;
  }

  state.attempted.add(failedKey);
  const ceiling = state.decision.tierIndex;
  const available = toAvailable(ctx).filter((model) => !state.attempted.has(`${model.provider}/${model.id}`));
  let chains: Array<{ tier: number; targets: RouteTarget[] }>;
  if (state.decision.routingProfile === "low-restriction") {
   chains = [
    { tier: ceiling, targets: kindCandidatesFrom(runtime.config, runtime.config.lowRestriction.kindModels, state.analysis.kind, ceiling) },
    ...Array.from({ length: ceiling + 1 }, (_, offset) => ({
     tier: ceiling - offset,
     targets: runtime.config.lowRestriction.routes[TIERS[ceiling - offset]],
    })),
   ];
  } else {
   const free = runtime.config.free.enabled ? runtime.config.free.pool.filter((target) =>
    available.some((model) => model.provider === target.provider && model.id === target.model)) : [];
   chains = [
    ...(runtime.config.free.policy === "prefer" ? [{ tier: 0, targets: free }] : []),
    { tier: ceiling, targets: kindCandidates(runtime.config, state.analysis.kind, ceiling) },
    ...Array.from({ length: ceiling + 1 }, (_, offset) => ({
     tier: ceiling - offset, targets: runtime.config.routes[TIERS[ceiling - offset]],
    })),
    ...(runtime.config.free.policy === "fallback-only" ? [{ tier: 0, targets: free }] : []),
   ];
  }
  const reason = rateLimited ? `${failedKey} rate-limited; rerouting` : `recovering unavailable model ${failedKey}`;
  for (const chain of chains) {
   const pick = firstAvailable(available, chain.targets, eligibilityFor(runtime));
   if (!pick) continue;
   const decision: Decision = {
    ...state.decision, ...pick, tier: TIERS[chain.tier], tierIndex: chain.tier,
    held: false, reason,
    notes: rateLimited ? [`${failedKey} parked ${duration}`] : [],
   };
   // Recovery offers only accept/reject, so confirmation cannot escape the approved ceiling.
   if (runtime.config.mode === "notify") return;
   if (runtime.config.mode === "confirm" || runtime.config.confirm.tiers.includes(decision.tier)) {
    if (typeof ctx.ui?.input !== "function") return;
    const answer = await ctx.ui.input(`Recover on ${decisionModelKey(decision)}? Y/Enter accept · N cancel`,
     undefined, runtime.config.confirm.timeoutMs > 0 ? { timeout: runtime.config.confirm.timeoutMs } : undefined);
    if (answer === undefined ? runtime.config.confirm.onTimeout === "reject" : !/^(y|yes)?$/i.test(answer.trim())) return;
   }
   const model = ctx.modelRegistry?.find?.(pick.model.provider, pick.model.id);
   if (!model || !eligibleTarget(pick.target, pick.model, eligibilityFor(runtime)) || ctx.signal?.aborted) return;
   state.attempted.add(`${pick.model.provider}/${pick.model.id}`);
   if (!(await switchModel(model))) return;
   if (pick.target.thinkingLevel) setThinking(pick.target.thinkingLevel);
   runtime.lastDecision = decision;
   runtime.appliedTierIndex = decision.tierIndex;
   appendDecisionEntry(state.analysis, decision, "rerouted", runtime);
   notify(ctx, `jev-router: ${decision.reason}; continuing on ${decisionModelKey(decision)}`, "warning");
   return { entries: [...boundary.entries, { type: "context_edit", targetId: boundary.messageEntryId, replacement: null }], continue: true } as never;
  }
  notify(ctx, rateLimited
   ? `jev-router: ${failedKey} rate-limited and parked ${duration}; no eligible model remains. Failure left visible.`
   : "jev-router: unavailable model parked; no eligible recovery model remains. Failure left visible.", "warning");
 });


  // The routing hook: classify the prompt with Jev, then switch models in place.
  pi.on("input", async (event, ctx) => {
  runtime.recovery = undefined;
  runtime.handledFailureKey = undefined;
    if (!runtime.config.enabled) return { action: "continue" };
    if (event.source === "extension") return { action: "continue" };
    if (event.images?.length && !event.text?.trim()) {
      const notes: string[] = [];
      const blocked = submissionBlocked(ctx, runtime, notes);
      if (!blocked && notes.length) notify(ctx, notes.join("\n"), "warning");
      return { action: blocked ? "handled" : "continue" };
    }

    const text = event.text ?? "";
    const hasHistory = (historyExcerpt(ctx, 1)?.length ?? 0) > 0;
    const skip = shouldSkip(text, runtime.config, hasHistory);
    if (skip) {
      const notes: string[] = [];
      if (skip === "empty" || skip === "slash command" ||
        (!aboveTierCeiling(currentModelKey(ctx), runtime.config) && currentQuotaAllowed(ctx, runtime, notes))) {
        if (notes.length) notify(ctx, notes.join("\n"), "warning");
        appendSkipEntry(skip, ctx, runtime);
        return { action: "continue" };
      }
    }

    runtime.lastPrompt = text.trim();
    setStatus(ctx, "jev-router:…");
    try {
      const result = await analyse(text, ctx, runtime);
      if ("error" in result) {
        statusLine(ctx, runtime);
        notify(ctx, `jev-router: ${result.error}`, "warning");
        return { action: submissionBlocked(ctx, runtime, runtime.routeNotes) ? "handled" : "continue" };
      }
      const { analysis, decision } = result;
      runtime.lastAnalysis = analysis;
      if (!decision) {
        const blocked = submissionBlocked(ctx, runtime, runtime.routeNotes);
        appendSkipEntry(
          "no route available",
          ctx,
          runtime,
          blocked,
          runtime.routeNotes.some((note) => note.includes("low-restriction profile unavailable"))
            ? "low-restriction"
            : "normal",
        );
        if (runtime.routeNotes.length) notify(ctx, `jev-router: no eligible route\n${runtime.routeNotes.join("\n")}`, "warning");
        statusLine(ctx, runtime);
        return { action: blocked ? "handled" : "continue" };
      }
      const applied = await applyDecision(analysis, decision, ctx, runtime);
      if (applied.blocked) return { action: "handled" };
   if ((runtime.config.recovery.enabled || runtime.config.rateLimit.enabled) && ["kept", "switched", "rerouted"].includes(applied.action)) {
    runtime.recovery = { decision: { ...decision, notes: [...decision.notes] }, analysis, attempted: new Set(), toolsRan: false };
   }
    } catch (error) {
      statusLine(ctx, runtime);
      const message = errorMessage(error);
      if (!/abort/i.test(message)) notify(ctx, `jev-router: ${message}`, "warning");
      if (submissionBlocked(ctx, runtime, runtime.routeNotes)) return { action: "handled" };
    }
    return { action: "continue" };
  });

  if (hasCommands) pi.registerCommand("jev-router", {
  description: "TypeSafe Jev model router: status, quota, on/off, mode, budget, suggest [--write]",
    handler: async (args, ctx) => {
      const [sub, ...rest] = args.trim().split(/\s+/).filter(Boolean);
      switch ((sub ?? "status").toLowerCase()) {
    case "recovery": {
     if (rest[0] === "clear") {
      notify(ctx, runtime.parking?.clear() ? "jev-router: model parks cleared" : "jev-router: parks cleared in memory; state file could not be saved", "warning");
     } else {
      notify(ctx, [`recovery: ${runtime.config.recovery.enabled ? "on" : "off"}`, `rate limits: ${runtime.config.rateLimit.enabled ? "on" : "off"}`, ...(runtime.parking?.list() ?? [])].join("\n"), "info");
     }
     return;
    }
        case "on":
          runtime.config.enabled = true;
          statusLine(ctx, runtime);
          notify(ctx, "jev-router enabled", "info");
          return;
        case "off":
          runtime.config.enabled = false;
          statusLine(ctx, runtime);
          notify(ctx, "jev-router disabled", "info");
          return;
        case "mode": {
          const mode = (rest[0] ?? "").toLowerCase();
          if (mode !== "auto" && mode !== "confirm" && mode !== "notify") {
            notify(ctx, "usage: /jev-router mode auto|confirm|notify", "warning");
            return;
          }
          runtime.config.mode = mode;
          statusLine(ctx, runtime);
          notify(ctx, `jev-router mode: ${mode}`, "info");
          return;
        }
        case "budget": {
          const [, amountRaw] = rest;
          const amount = Number.parseFloat(amountRaw ?? "");
          if (!Number.isFinite(amount) || amount <= 0) {
            notify(ctx, "usage: /jev-router budget daily|monthly <usd>", "warning");
            return;
          }
          if (rest[0] === "daily") runtime.config.budget.dailyUsd = amount;
          else if (rest[0] === "monthly") runtime.config.budget.monthlyUsd = amount;
          else {
            notify(ctx, "usage: /jev-router budget daily|monthly <usd>", "warning");
            return;
          }
          statusLine(ctx, runtime);
          notify(ctx, `budget ${rest[0]} cap: ${formatUsd(amount)} (session only — persist in pi-jev-model-router.json)`, "info");
     return;
    }
    case "quota": {
      const codexConfig = runtime.config.quota["openai-codex"];
      const zaiConfig = runtime.config.quota.zai;
      const lines = [
        ...describeQuotaStatus({
          config: codexConfig,
          snapshot: runtime.quota?.snapshot,
          lastError: runtime.quota?.lastError,
          restored: runtime.quota?.restored,
        }),
        ...describeZaiQuotaStatus(zaiConfig, runtime.zaiQuota?.snapshot, runtime.zaiQuota?.lastError),
      ];
      notify(ctx, lines.join("\n"), codexConfig?.enabled || zaiConfig?.enabled ? "info" : "warning");
      return;
    }
        case "revert": {
          if (!runtime.previousModelKey) {
            notify(ctx, "no previous model recorded", "warning");
            return;
          }
          if (aboveTierCeiling(runtime.previousModelKey, runtime.config)) {
            notify(ctx, `cannot revert: previous model is above the tier ceiling (${runtime.config.maxTier})`, "warning");
            return;
          }
          const [provider, ...idParts] = runtime.previousModelKey.split("/");
          const model =
            typeof ctx.modelRegistry?.find === "function"
              ? ctx.modelRegistry.find(provider, idParts.join("/"))
              : undefined;
          if (!model) {
            notify(ctx, `previous model not found: ${runtime.previousModelKey}`, "warning");
            return;
          }
          if (runtime.lowRestrictionPinned && !lowRestrictionCompatible(runtime.config, model)) {
            notify(ctx, "cannot revert out of the low-restriction session profile", "warning");
            return;
          }
          const notes: string[] = [];
          const target = runtime.lowRestrictionPinned
            ? lowRestrictionTargetForModel(runtime.config, model)
            : targetForModel(runtime.config, model);
          if (!target) {
            notify(ctx, `cannot revert: ${runtime.previousModelKey} is not in the low-restriction profile`, "warning");
            return;
          }
          if (!eligibleTarget(target, model, eligibilityFor(runtime), notes)) {
            notify(ctx, `cannot revert: model is quota-ineligible\n${notes.join("\n")}`, "warning");
            return;
          }
          await switchModel(model);
          notify(ctx, `reverted to ${runtime.previousModelKey}`, "info");
          return;
        }
        case "why": {
          if (!runtime.lastPrompt) {
            notify(ctx, "no routed prompt yet in this session", "warning");
            return;
          }
          const result = await analyse(runtime.lastPrompt, ctx, runtime);
          if ("error" in result) {
            notify(ctx, result.error, "warning");
            return;
          }
          const { analysis, decision } = result;
          notify(ctx, 
            [
              formatAnalysis(analysis),
              "",
              decision ? describeDecision(decision) : "no route available",
              runtime.routeNotes.length ? runtime.routeNotes.join("\n") : "",
            ]
              .filter(Boolean)
              .join("\n"),
            "info",
          );
          return;
        }
        case "suggest": {
          const loaded = loadScores(runtime.config.ranking.scoresFile);
          if (!loaded.ok) {
            notify(ctx, `jev-router suggest: ${loaded.error}`, "warning");
            return;
          }
          runtime.models = toAvailable(ctx);
          const { routes, kindModels, unmatched } = suggestRoutes(runtime.config, runtime.models, loaded.scores);
          const json = JSON.stringify({ routes, kindModels }, null, 2);
          const write = rest.includes("--write");
          const file = configPaths().generated;
          if (write) {
            if (Object.keys(routes).length === 0 && Object.keys(kindModels).length === 0) {
              notify(ctx, "jev-router suggest: nothing to write, none of the scored models are in pi's catalogue", "warning");
              return;
            }
            const tmp = `${file}.${randomUUID()}.tmp`;
            try {
              mkdirSync(dirname(file), { recursive: true });
              writeFileSync(tmp, `${json}\n`);
              renameSync(tmp, file);
            } catch (error) {
              notify(ctx, `jev-router suggest: can't write ${file}: ${error instanceof Error ? error.message : String(error)}`, "warning");
              return;
            } finally {
              try {
                rmSync(tmp, { force: true });
              } catch { /* best-effort cleanup */ }
            }
            runtime.config = loadConfig(ctx.cwd);
            statusLine(ctx, runtime);
          }
          notify(
            ctx,
            [
              `suggested ${Object.keys(routes).length} tier(s) and ${Object.keys(kindModels).length} kind specialist(s) from ${Object.keys(loaded.scores.models).length - unmatched.length} scored model(s)`,
              unmatched.length > 0 ? `not in pi's catalogue: ${unmatched.join(", ")}` : "",
              write
                ? `wrote ${file} and applied it (hand-edited config still wins per tier/kind)`
                : "preview only: run /jev-router suggest --write to save and apply it",
              json,
            ]
              .filter(Boolean)
              .join("\n"),
            "info",
          );
          return;
        }
        case "status":
        default: {
          const spend = spendSnapshot(runtime.ledger, runtime.config.budget);
          const lines = [
            `enabled: ${runtime.config.enabled}`,
            `mode: ${runtime.config.mode}`,
            `max tier: ${runtime.config.maxTier ?? "none"}`,
            `context: ${runtime.config.context ?? "none"}`,
            `jev model: ${runtime.config.jevModel}`,
            `api key: ${hasApiKey(runtime.config) ? `${runtime.config.apiKeyEnv} ✓` : "missing"}`,
            `current model: ${currentModelKey(ctx) ?? "unknown"}`,
            `spend today: ${formatUsd(spend.today)}${spend.dailyCap ? ` / ${formatUsd(spend.dailyCap)}` : ""}`,
            `spend month: ${formatUsd(spend.month)}${spend.monthlyCap ? ` / ${formatUsd(spend.monthlyCap)}` : ""}`,
            `budget pressure: ${spend.pressure > 0 ? `${(spend.pressure * 100).toFixed(0)}%` : "no caps set"}`,
            ...lowRestrictionStatusLines(runtime),
      quotaSummary({
       config: runtime.config.quota["openai-codex"],
       snapshot: runtime.quota?.snapshot,
       lastError: runtime.quota?.lastError,
       restored: runtime.quota?.restored,
      }),
      zaiQuotaSummary(runtime.config.quota.zai, runtime.zaiQuota?.snapshot, runtime.zaiQuota?.lastError),
      `recovery: ${runtime.config.recovery.enabled ? "on" : "off"}`,
      `rate limits: ${runtime.config.rateLimit.enabled ? "on" : "off"}`,
      ...(runtime.parking?.list() ?? []),
      ...expiredTargetNotes(runtime.config),
            `cache-aware: ${runtime.config.cache.aware ? `on (cap ${formatUsd(runtime.config.cache.maxPenaltyUsd)}, deadband ${runtime.config.cache.deadband})` : "off"}`,
            `built-in models: ${runtime.config.useDefaultModels ? "on" : "off (config-only)"}`,
            `jev requests: ${runtime.ledger.jev.requests}`,
            "",
            "routes:",
            ...TIERS.map((tier) => {
              const route = runtime.config.routes[tier];
              if (route.length === 0) return tier === "xpremium" ? `    ${tier.padEnd(9)} (off)` : `  ✗ ${tier.padEnd(9)} (none configured)`;
              const pick = firstAvailable(runtime.models, route, eligibilityFor(runtime));
              const marker = pick ? "✓" : "✗";
              const label = pick ? `${pick.model.provider}/${pick.model.id}` : `${route[0]?.provider}/${route[0]?.model}`;
              const alts = route.length > 1 ? ` (+${route.length - 1} fallback${route.length > 2 ? "s" : ""})` : "";
              return `  ${marker} ${tier.padEnd(9)} ${label}${alts}`;
            }),
            "",
            `kind specialists (${Object.keys(runtime.config.kindModels).length}):`,
            ...Object.entries(runtime.config.kindModels).map(([kind, chain]) => {
              const ok = firstAvailable(runtime.models, chain, eligibilityFor(runtime)) !== undefined;
              return `  ${ok ? "✓" : "✗"} ${kind.padEnd(10)} ${describeKindRoutes(runtime.config, runtime.models, kind, eligibilityFor(runtime))}`;
            }),
            runtime.config.free.enabled
              ? `  free pool (${runtime.config.free.policy}, ${runtime.config.free.pool.length} configured) is tried ${runtime.config.free.policy === "prefer" ? "before these" : "after every tier"}`
              : "  free pool: off",
            "",
            runtime.lastDecision ? `last: ${describeDecision(runtime.lastDecision)}` : "last: none",
            "",
            "commands: /jev-router on|off|mode|budget|why|revert|suggest [--write] · /jev-route <text>",
          ];
          notify(ctx, lines.join("\n"), "info");
          return;
        }
      }
    },
  });

  if (hasCommands) pi.registerCommand("jev-route", {
    description: "Ask Jev which model tier a request deserves (no switching)",
    handler: async (args, ctx) => {
      const text = args.trim() || runtime.lastPrompt || "";
      if (!text) {
        notify(ctx, "usage: /jev-route <text>", "warning");
        return;
      }
      const result = await analyse(text, ctx, runtime);
      if ("error" in result) {
        notify(ctx, result.error, "warning");
        return;
      }
      const { analysis, decision } = result;
      notify(ctx, 
        [formatAnalysis(analysis), "", decision ? describeDecision(decision) : "no route available", ...runtime.routeNotes].join("\n"),
        "info",
      );
    },
  });

  if (hasTools) pi.registerTool({
    name: "jev_route",
    label: "Jev Route",
    description:
      "Ask TypeSafe Jev what kind of work a request is, which model tier it deserves, and whether it is likely to require an opt-in low-restriction model. Returns typed judgments (task kind, complexity, capability deserved, deep-reasoning need, provider-refusal risk) plus a recommended model from the configured profile. Use when deciding how much model to spend on a subtask.",
    promptSnippet: "Classify a request with TypeSafe Jev and get a recommended model tier",
    parameters: Type.Object({
      request: Type.String({ description: "The request or task text to classify" }),
    }),
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const result = await analyse(params.request, ctx, runtime);
      if ("error" in result) {
        return { content: [{ type: "text", text: `jev_route error: ${result.error}` }], details: undefined, isError: true };
      }
      const { analysis, decision } = result;
      const text = [
        formatAnalysis(analysis),
        "",
        decision ? describeDecision(decision) : "no route available",
        runtime.routeNotes.length ? `notes: ${runtime.routeNotes.join("; ")}` : "",
      ]
        .filter(Boolean)
        .join("\n");
      return {
        content: [{ type: "text", text }],
        details: { analysis, decision, notes: [...runtime.routeNotes] },
      };
    },
  });
}