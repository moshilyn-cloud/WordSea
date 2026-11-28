import { createHash, randomUUID } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import type { ExtensionContext, ProviderContextPrefix } from "@oh-my-pi/pi-coding-agent";

const project = resolve(import.meta.dir, "..");
const workspace = resolve(project, "../..");
const idleLimit = 8 * 60 * 60 * 1000;
const graphNames = [
	["time", "时间"],
	["goodness", "好"],
	["relationship", "与我的关系"],
] as const;

interface SnapshotState {
	revision?: string;
	compaction?: string;
	lastActivity: number;
}

export function createWordSeaContext() {
	const root = resolve(
		process.env.WORDSEA_DIR ?? process.env.TSUMUGI_WORDSEA_DIR ?? join(project, "runtime/wordsea"),
	);
	const python =
		process.env.WORDSEA_PYTHON ??
		process.env.TSUMUGI_WORDSEA_PYTHON ??
		(process.platform === "win32" ? "python.exe" : "python");
	const seed =
		process.env.WORDSEA_SEED ??
		process.env.TSUMUGI_WORDSEA_SEED ??
		join(project, "datasets/locomo_confounds_80/organized_v2/image_memories.json");
	const model =
		process.env.WORDSEA_MODEL ?? process.env.TSUMUGI_WORDSEA_MODEL ?? join(project, "models/bge-base-zh");
	let sessionId: string | undefined;
	let state: SnapshotState = { lastActivity: 0 };
	let prefix: ProviderContextPrefix | undefined;
	let attemptedCompaction: string | undefined;
	let attempted = false;

	async function run<T>(
		operation: "render" | "candidates" | "write" | "reinforce" | "recall" | "update",
		data: unknown,
		signal?: AbortSignal,
	) {
		const proc = Bun.spawn(
			[python, "-B", "-X", "utf8", "-m", "agent.store", operation, "--root", root, "--seed", seed, "--model", model],
			{
				cwd: project,
				env: { ...process.env, OMP_NUM_THREADS: "2", MKL_NUM_THREADS: "2", OPENBLAS_NUM_THREADS: "2" },
				stdin: new Blob([JSON.stringify(data)]),
				stdout: "pipe",
				stderr: "pipe",
				signal,
				timeout: operation === "render" ? 25_000 : 60_000,
			},
		);
		const [exit, output, error] = await Promise.all([
			proc.exited,
			new Response(proc.stdout).text(),
			new Response(proc.stderr).text(),
		]);
		signal?.throwIfAborted();
		if (exit !== 0) throw new Error(error.trim().split(/\r?\n/).at(-1) || `WordSea 退出，状态 ${exit}`);
		return JSON.parse(output) as T;
	}

	const statePath = (id: string) => join(root, "sessions", createHash("sha256").update(id).digest("hex") + ".json");

	async function save(id: string, value: SnapshotState) {
		await mkdir(join(root, "sessions"), { recursive: true });
		const path = statePath(id);
		const temp = path + "." + randomUUID() + ".tmp";
		try {
			await writeFile(temp, JSON.stringify(value));
			await rename(temp, path);
		} finally {
			await rm(temp, { force: true });
		}
	}

	async function selectSession(ctx: ExtensionContext) {
		const id = ctx.sessionManager.getSessionId();
		if (id === sessionId) return id;
		const path = statePath(id);
		state = (await Bun.file(path).exists())
			? (JSON.parse(await readFile(path, "utf8")) as SnapshotState)
			: { lastActivity: 0 };
		prefix = undefined;
		attempted = false;
		sessionId = id;
		return id;
	}

	async function loadPrefix(revision: string): Promise<ProviderContextPrefix> {
		if (!/^[a-f0-9]{32}$/.test(revision)) throw new Error("记忆图版本无效");
		const files = await Promise.all(
			graphNames.map(([stem]) => readFile(join(root, "graphs", revision, stem + ".png"))),
		);
		const content: ProviderContextPrefix["content"] = [{ type: "text", text: "WordSea 记忆图" }];
		for (const [index, [, label]] of graphNames.entries()) {
			content.push(
				{ type: "text", text: label },
				{
					type: "image",
					mimeType: "image/png",
					data: files[index].toString("base64"),
				},
			);
		}
		return { role: "user", synthetic: true, timestamp: 0, content };
	}

	return {
		run,
		revision: (ctx: ExtensionContext) =>
			ctx.sessionManager.getSessionId() === sessionId && prefix ? state.revision : undefined,
		async provide(ctx: ExtensionContext) {
			const id = await selectSession(ctx);
			const compaction = ctx.sessionManager.getBranch().findLast(entry => entry.type === "compaction")?.id;
			if (!attempted || compaction !== attemptedCompaction) {
				attempted = true;
				attemptedCompaction = compaction;
				if (!state.revision || compaction !== state.compaction || Date.now() - state.lastActivity >= idleLimit) {
					try {
						const { revision } = await run<{ revision: string }>("render", {});
						const next = { revision, compaction, lastActivity: Date.now() };
						const rendered = await loadPrefix(revision);
						await save(id, next);
						state = next;
						prefix = rendered;
					} catch (error) {
						ctx.ui.notify(`辞海记忆图更新失败：${error instanceof Error ? error.message : error}`, "warning");
					}
				}
			}
			if (!prefix && state.revision) {
				try {
					prefix = await loadPrefix(state.revision);
				} catch (error) {
					ctx.ui.notify(`辞海记忆图读取失败：${error instanceof Error ? error.message : error}`, "warning");
				}
			}
			return prefix;
		},
		async end(ctx: ExtensionContext) {
			attempted = false;
			if (ctx.sessionManager.getSessionId() !== sessionId || !sessionId || !state.revision) return;
			state = { ...state, lastActivity: Date.now() };
			await save(sessionId, state);
		},
	};
}

export type WordSeaContext = ReturnType<typeof createWordSeaContext>;
