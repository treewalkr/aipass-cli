/**
 * pi extension: use Gemini Enterprise models (through aipass-cli) as a pi provider.
 *
 * aipass-cli's `ge-serve` exposes an OpenAI-compatible endpoint on localhost; this
 * extension registers it as the `aipass` provider, discovers its models, and starts
 * the server on demand (detached, so several pi sessions can share it; it exits on
 * its own after 30 idle minutes).
 *
 * Environment:
 *   AIPASS_URL        server base URL           (default http://127.0.0.1:8787)
 *   AIPASS_SERVE_KEY  bearer token for the server (optional; passed to ge-serve too)
 *   AIPASS_SERVE_CMD  command that starts the server, e.g. "ge-serve" (default: uv run
 *                     --project <this repo> ge-serve)
 *   AIPASS_AUTOSTART  set to 0 to never start the server
 */

import { spawn } from "node:child_process";
import { existsSync, fstatSync, mkdirSync, openSync, readFileSync, realpathSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PROVIDER = "aipass";
const BASE_URL = (process.env.AIPASS_URL ?? "http://127.0.0.1:8787").replace(/\/+$/, "");
const API_KEY = process.env.AIPASS_SERVE_KEY ?? "aipass-local";
const CACHE_DIR = join(homedir(), ".cache", "aipass-cli");
const CATALOG_FILE = join(CACHE_DIR, "models-catalog.json");
const SERVER_LOG = join(CACHE_DIR, "ge-serve.log");
const IDLE_EXIT_SECONDS = 1800;
const START_TIMEOUT_MS = 60_000; // first start may need to read the login from Ardia again
const HEALTH_TTL_MS = 15_000;

interface CatalogModel {
	id: string;
	name?: string;
	context_window?: number;
	max_tokens?: number;
}

// Used only when the server has never run on this machine.
const FALLBACK_MODELS: CatalogModel[] = [
	{ id: "auto", name: "Auto (Gemini Enterprise)" },
	{ id: "gemini-3.5-flash", name: "Gemini 3.5 Flash (Gemini Enterprise)" },
	{ id: "gemini-4-neon", name: "Gemini 4 Neon (Gemini Enterprise)" },
	{ id: "gemini-3.1-pro-preview", name: "Gemini 3.1 Pro Preview (Gemini Enterprise)" },
];

function toModelConfig(m: CatalogModel) {
	return {
		id: m.id,
		name: m.name ?? m.id,
		reasoning: true,
		// Gemini Enterprise thinking levels; xhigh/max are not offered.
		thinkingLevelMap: { minimal: "minimal", low: "low", medium: "medium", high: "high" },
		input: ["text"] as ("text" | "image")[],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: m.context_window ?? 800_000,
		maxTokens: m.max_tokens ?? 65_536,
		compat: {
			supportsStore: false,
			supportsDeveloperRole: false,
			supportsReasoningEffort: true,
			thinkingFormat: "openai" as const,
			supportsUsageInStreaming: true,
			maxTokensField: "max_tokens" as const,
		},
	};
}

function authHeaders(): Record<string, string> {
	return { Authorization: `Bearer ${API_KEY}` };
}

async function fetchModels(timeoutMs: number, signal?: AbortSignal): Promise<CatalogModel[] | undefined> {
	try {
		const res = await fetch(`${BASE_URL}/v1/models`, {
			headers: authHeaders(),
			signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs),
		});
		if (!res.ok) return undefined;
		const body = (await res.json()) as { data?: CatalogModel[] };
		return body.data?.length ? body.data : undefined;
	} catch {
		return undefined;
	}
}

function readCatalog(): CatalogModel[] | undefined {
	try {
		const body = JSON.parse(readFileSync(CATALOG_FILE, "utf8")) as { models?: CatalogModel[] };
		return body.models?.length ? body.models : undefined;
	} catch {
		return undefined;
	}
}

const LOGIN_WARN_EVERY_MS = 30 * 60_000;
let loginWarning = ""; // from the last health check: the saved login is about to run out
let lastLoginWarning = 0;

async function isHealthy(timeoutMs = 1500): Promise<boolean> {
	try {
		const res = await fetch(`${BASE_URL}/health`, { headers: authHeaders(), signal: AbortSignal.timeout(timeoutMs) });
		const body = (await res.json().catch(() => ({}))) as { login_warning?: string };
		loginWarning = body.login_warning ?? "";
		return res.ok;
	} catch {
		return false;
	}
}

function extensionDir(): string {
	try {
		return dirname(realpathSync(fileURLToPath(import.meta.url)));
	} catch {
		return realpathSync(__dirname);
	}
}

function serverCommand(): { cmd: string; args: string[] } {
	const port = new URL(BASE_URL).port || "8787";
	const serveArgs = ["--port", port, "--idle-exit", String(IDLE_EXIT_SECONDS)];
	const custom = process.env.AIPASS_SERVE_CMD?.trim();
	if (custom) {
		const [cmd, ...rest] = custom.split(/\s+/);
		return { cmd, args: [...rest, ...serveArgs] };
	}
	const repo = resolve(extensionDir(), "..", "..");
	if (existsSync(join(repo, "pyproject.toml"))) {
		return { cmd: "uv", args: ["run", "--quiet", "--project", repo, "ge-serve", ...serveArgs] };
	}
	return { cmd: "ge-serve", args: serveArgs };
}

let lastHealthy = 0;
let starting: Promise<void> | undefined;

/** The last "error: …" ge-serve logged after byte `from` (e.g. an expired login), with its details. */
function startupError(from: number): string {
	try {
		const text = readFileSync(SERVER_LOG).subarray(from).toString("utf8");
		const at = Math.max(text.startsWith("error: ") ? 0 : -1, text.lastIndexOf("\nerror: ") + 1 || -1);
		return at < 0 ? "" : text.slice(at).trim().replace(/^error: /, "").slice(0, 500);
	} catch {
		return "";
	}
}

async function startServer(): Promise<void> {
	if (process.env.AIPASS_AUTOSTART === "0") {
		throw new Error(`aipass server is not running at ${BASE_URL} and AIPASS_AUTOSTART=0`);
	}
	const { cmd, args } = serverCommand();
	mkdirSync(CACHE_DIR, { recursive: true, mode: 0o700 });
	const log = openSync(SERVER_LOG, "a", 0o600);
	const logStart = fstatSync(log).size;
	const child = spawn(cmd, args, {
		detached: true,
		stdio: ["ignore", log, log],
		env: { ...process.env, ...(process.env.AIPASS_SERVE_KEY ? { AIPASS_SERVE_KEY: API_KEY } : {}) },
	});
	let exited: number | null = null;
	child.on("exit", (code) => {
		exited = code ?? -1;
	});
	child.on("error", () => {
		exited = -1;
	});
	child.unref();

	const deadline = Date.now() + START_TIMEOUT_MS;
	while (Date.now() < deadline) {
		if (await isHealthy(1000)) return;
		if (exited !== null) {
			// Another pi session may have won the race for the port.
			if (await isHealthy(1000)) return;
			const reason = startupError(logStart);
			throw new Error(reason || `ge-serve exited with code ${exited}; see ${SERVER_LOG}`);
		}
		await new Promise((r) => setTimeout(r, 400));
	}
	throw new Error(`ge-serve did not become healthy within ${START_TIMEOUT_MS / 1000}s; see ${SERVER_LOG}`);
}

async function ensureServer(): Promise<void> {
	if (Date.now() - lastHealthy < HEALTH_TTL_MS) return;
	if (await isHealthy()) {
		lastHealthy = Date.now();
		return;
	}
	starting ??= startServer().finally(() => {
		starting = undefined;
	});
	await starting;
	lastHealthy = Date.now();
}

export default async function aipass(pi: ExtensionAPI) {
	const models = (await fetchModels(1500)) ?? readCatalog() ?? FALLBACK_MODELS;

	pi.registerProvider(PROVIDER, {
		name: "Gemini Enterprise (aipass)",
		baseUrl: `${BASE_URL}/v1`,
		apiKey: API_KEY,
		api: "openai-completions",
		models: models.map(toModelConfig),
		async refreshModels(context) {
			const live = await fetchModels(5000, context.signal);
			return (live ?? readCatalog() ?? FALLBACK_MODELS).map(toModelConfig);
		},
	});

	// Make sure the server is up right before each aipass request (it may have
	// exited when idle, or never started).
	pi.on("before_provider_request", async (_event, ctx) => {
		if (ctx.model?.provider !== PROVIDER) return undefined;
		await ensureServer();
		if (loginWarning && Date.now() - lastLoginWarning > LOGIN_WARN_EVERY_MS) {
			lastLoginWarning = Date.now();
			ctx.ui?.notify?.(`aipass: ${loginWarning}`, "warning");
		}
		return undefined;
	});

	// Warm it up when a session starts on an aipass model, without blocking startup.
	pi.on("session_start", async (_event, ctx) => {
		if (ctx.model?.provider !== PROVIDER) return;
		ensureServer().catch((err: Error) => {
			ctx.ui?.notify?.(`aipass: ${err.message}`, "error");
		});
	});

	pi.on("model_select", async (event, ctx) => {
		if (event.model.provider !== PROVIDER) return;
		ensureServer().catch((err: Error) => {
			ctx.ui?.notify?.(`aipass: ${err.message}`, "error");
		});
	});

	pi.registerCommand("aipass", {
		description: "Show the aipass (Gemini Enterprise) bridge status, today's usage and fallback",
		handler: async (_args, ctx) => {
			try {
				const res = await fetch(`${BASE_URL}/health`, { headers: authHeaders(), signal: AbortSignal.timeout(2000) });
				const body = (await res.json()) as Record<string, unknown>;
				let usage = "";
				try {
					const u = await fetch(`${BASE_URL}/v1/usage`, { headers: authHeaders(), signal: AbortSignal.timeout(2000) });
					const data = (await u.json()) as {
						today?: { model: string; requests: number; exhausted: boolean }[];
						fallback?: string[];
					};
					const rows = (data.today ?? []).map((r) => `${r.model} ${r.requests}${r.exhausted ? " (quota used up)" : ""}`);
					usage = `\ntoday: ${rows.join(", ") || "no requests"}\nfallback: ${(data.fallback ?? []).join(" → ") || "off"}`;
				} catch {
					// older ge-serve without /v1/usage
				}
				ctx.ui.notify(`aipass bridge at ${BASE_URL}: ${JSON.stringify(body)}${usage}`, "info");
			} catch {
				ctx.ui.notify(`aipass bridge not running at ${BASE_URL} (it starts on the next request); log: ${SERVER_LOG}`, "warning");
			}
		},
	});
}
