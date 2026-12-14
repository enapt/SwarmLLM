// OpenClaw provider plugin for SwarmLLM — a peer-to-peer inference network
// exposed as an OpenAI-compatible server on the user's own machine.
//
// Built on the same SDK helper OpenClaw's bundled vLLM and SGLang providers
// use, so it inherits their onboarding wizard entry, non-interactive setup
// flags, and live model discovery from `GET <baseUrl>/models`. A SwarmLLM
// node reports each model's usable context under `context_length`, which is
// the field that discovery reads; without it OpenClaw would assume a 128k
// window and every agent turn would be refused as too long.
import type { ProviderPlugin } from "openclaw/plugin-sdk/plugin-entry";
import {
  buildProviderReplayFamilyHooks,
  defineSelfHostedOpenAICompatibleProvider,
} from "openclaw/plugin-sdk/provider-model-shared";
import {
  SWARMLLM_DEFAULT_API_KEY_ENV_VAR,
  SWARMLLM_DEFAULT_BASE_URL,
  SWARMLLM_DOCS_URL,
  SWARMLLM_MODEL_PLACEHOLDER,
  SWARMLLM_PROVIDER_LABEL,
} from "./defaults.js";

/**
 * Shown when a `swarmllm/<model>` ref cannot be resolved. Two causes in
 * practice: no key, so discovery never ran — the hint names the key first —
 * or a key and a model the swarm does not serve right now, where it points at
 * the live list instead (OpenClaw's bundled vLLM provider splits it the same
 * way). Both are explained at the README anchor.
 */
export function buildSwarmLlmUnknownModelHint(ctx?: {
  env?: Record<string, string | undefined>;
  baseUrl?: string;
}): string {
  const models = `${ctx?.baseUrl ?? SWARMLLM_DEFAULT_BASE_URL}/models`;
  if (ctx?.env?.[SWARMLLM_DEFAULT_API_KEY_ENV_VAR]?.trim()) {
    return (
      `${SWARMLLM_PROVIDER_LABEL} serves only the models listed at ${models} right now. ` +
      `Run "openclaw models list --refresh --provider swarmllm" and pick one. See ${SWARMLLM_DOCS_URL}`
    );
  }
  return (
    `${SWARMLLM_PROVIDER_LABEL} lists the models it can serve at ${models}. ` +
    `Set ${SWARMLLM_DEFAULT_API_KEY_ENV_VAR} to the key in the node's data directory (Settings → Access Token), ` +
    `or run "openclaw configure", then pick a listed model. See ${SWARMLLM_DOCS_URL}`
  );
}

type PrepareDynamicModel = NonNullable<ProviderPlugin["prepareDynamicModel"]>;
type DynamicModelContext = Parameters<PrepareDynamicModel>[0];

/** What `prepareSwarmLlmDynamicModel` reaches outside itself; a test hands in its own. */
export type SwarmLlmDynamicModelDeps = {
  resolveKey: (ctx: DynamicModelContext) => Promise<string | undefined>;
  env: Record<string, string | undefined>;
};

/**
 * The key a node wants: OpenClaw's own answer for the provider (its env var,
 * the config, a stored login), else the env var the README sets. Imported
 * here, not at the top: the plugin also loads on OpenClaw releases older than
 * this SDK subpath, which never call the hook.
 */
async function resolveSwarmLlmKey(ctx: DynamicModelContext): Promise<string | undefined> {
  try {
    const { resolveApiKeyForProvider } = await import("openclaw/plugin-sdk/provider-auth-runtime");
    const auth = await resolveApiKeyForProvider({
      provider: "swarmllm",
      cfg: ctx.config,
      agentDir: ctx.agentDir,
      workspaceDir: ctx.workspaceDir,
    });
    const key = auth.apiKey?.trim();
    if (key) return key;
  } catch {
    // No key OpenClaw knows of: the env var below is the last place to look.
  }
  return process.env[SWARMLLM_DEFAULT_API_KEY_ENV_VAR]?.trim() || undefined;
}

/**
 * Resolves a `swarmllm/<model>` ref the cached catalog does not hold by asking
 * the node itself. `openclaw agent exec` runs in a fresh state directory with
 * no discovered catalog, so without this every discovered model was "Unknown
 * model" there while the same ref worked through the Gateway (measured on
 * OpenClaw 2026.12.10, 2026-12-14). The model comes back exactly as `models
 * list` shows it — the same discovery, so the same context window from the
 * node's `context_length` — or not at all, and the unknown-model hint stands.
 *
 * Prior art: OpenClaw's bundled llama.cpp and LM Studio providers answer the
 * same hook the same way (`prepareLlamaServerDynamicModel`: resolve the key,
 * read the server's `/models`, return the matching row).
 */
export async function prepareSwarmLlmDynamicModel(
  ctx: DynamicModelContext,
  deps: SwarmLlmDynamicModelDeps = { resolveKey: resolveSwarmLlmKey, env: process.env },
): ReturnType<PrepareDynamicModel> {
  const baseUrl = (ctx.providerConfig?.baseUrl?.trim() || SWARMLLM_DEFAULT_BASE_URL).replace(/\/+$/, "");
  const apiKey = await deps.resolveKey(ctx);
  if (!apiKey) return undefined;
  let models: Awaited<ReturnType<typeof import("openclaw/plugin-sdk/provider-setup").discoverOpenAICompatibleLocalModels>>;
  try {
    const { discoverOpenAICompatibleLocalModels } = await import("openclaw/plugin-sdk/provider-setup");
    models = await discoverOpenAICompatibleLocalModels({
      baseUrl,
      apiKey,
      label: SWARMLLM_PROVIDER_LABEL,
      discoverRuntimeContext: false,
      env: deps.env,
    });
  } catch {
    return undefined; // the unknown-model hint stands
  }
  const model = Array.isArray(models) ? models.find((m) => m.id === ctx.modelId) : undefined;
  if (!model) return undefined;
  return {
    ...model,
    provider: "swarmllm",
    api: ctx.providerConfig?.api ?? "openai-completions",
    baseUrl,
  };
}

/** Shown by `openclaw plugins inspect`; the SDK helper names every entry "Bundled … provider plugin". */
export const SWARMLLM_PLUGIN_DESCRIPTION =
  "SwarmLLM provider: models served by a SwarmLLM node and its peer-to-peer swarm";

const provider = defineSelfHostedOpenAICompatibleProvider({
  id: "swarmllm",
  label: SWARMLLM_PROVIDER_LABEL,
  hint: "Free models from a peer-to-peer swarm on your own machine",
  groupHint: "Peer-to-peer inference network",
  defaultBaseUrl: SWARMLLM_DEFAULT_BASE_URL,
  apiKeyEnvVar: SWARMLLM_DEFAULT_API_KEY_ENV_VAR,
  modelPlaceholder: SWARMLLM_MODEL_PLACEHOLDER,
  overrides: {
    ...buildProviderReplayFamilyHooks({
      family: "openai-compatible",
      dropReasoningFromHistory: false,
    }),
    buildUnknownModelHint: buildSwarmLlmUnknownModelHint,
    prepareDynamicModel: (ctx) => prepareSwarmLlmDynamicModel(ctx),
  },
});

export default { ...provider, description: SWARMLLM_PLUGIN_DESCRIPTION };
