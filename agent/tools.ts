import { createHash } from "node:crypto";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import type { WordSeaContext } from "./context";
import rememberDescription from "./prompts/辞海写入工具.md" with { type: "text" };
import reinforceDescription from "./prompts/辞海反馈工具.md" with { type: "text" };
import paramDocs from "./prompts/辞海写入参数.json" with { type: "json" };
import correctDescription from "./prompts/辞海修正工具.md" with { type: "text" };
import correctParamDocs from "./prompts/辞海修正参数.json" with { type: "json" };

export function registerWordSeaTools(
	pi: ExtensionAPI,
	wordsea: WordSeaContext,
	canUse: (ctx: ExtensionContext) => boolean,
) {
	const z = pi.zod;
	const unit = z.number().min(0).max(1);
	const dimension = z.enum(["time", "goodness", "relationship"]);
	const ids = z.array(z.string().regex(/^n\S+$/)).optional();
	const coordinate = z.number().min(0).max(1000);
	const remember = "wordsea_remember";
	const reinforce = "wordsea_reinforce";
	const correct = "wordsea_correct";
	const check = (ctx: ExtensionContext) => {
		if (!canUse(ctx)) throw new Error("本轮无法使用辞海记忆工具");
	};
	const receipt = (data: unknown) => ({
		content: [{ type: "text" as const, text: JSON.stringify(data) }],
		details: data,
	});

	pi.registerTool({
		name: remember,
		label: "写入辞海记忆",
		description: rememberDescription,
		loadMode: "essential",
		defaultInactive: true,
		approval: "write",
		parameters: z
			.object({
				action: z.enum(["candidates", "write"]).describe(paramDocs.action),
				text: z.string().trim().min(1).describe(paramDocs.text),
				description: z.string().trim().min(1).describe(paramDocs.description).optional(),
				color: z
					.string()
					.regex(/^#[0-9a-fA-F]{6}$/)
					.describe(paramDocs.color)
					.optional(),
				time: z
					.object({
						start: z.string().describe(paramDocs.time.start),
						end: z.string().describe(paramDocs.time.end),
						depth: unit.describe(paramDocs.time.depth),
					})
					.strict()
					.optional(),
				goodness: z
					.object({
						value: unit.describe(paramDocs.goodness.value),
						depth: unit.describe(paramDocs.goodness.depth),
					})
					.strict()
					.optional(),
				relationship: z
					.object({
						value: unit.describe(paramDocs.relationship.value),
						depth: unit.describe(paramDocs.relationship.depth),
					})
					.strict()
					.optional(),
				memberships: z
					.object({
						time: ids.describe(paramDocs.memberships.time),
						goodness: ids.describe(paramDocs.memberships.goodness),
						relationship: ids.describe(paramDocs.memberships.relationship),
					})
					.strict()
					.describe(paramDocs.memberships.guide)
					.optional(),
			})
			.strict(),
		async execute(id, params, signal, _onUpdate, ctx) {
			check(ctx);
			if (params.action === "candidates")
				return receipt(await wordsea.run("candidates", { text: params.text }, signal));
			if (!params.description || !params.color || !params.time || !params.goodness || !params.relationship) {
				throw new Error("写入时需要简述、颜色和三个维度");
			}
			const key = createHash("sha256")
				.update(JSON.stringify([ctx.sessionManager.getSessionId(), id]))
				.digest("hex")
				.slice(0, 32);
			return receipt(await wordsea.run("write", { ...params, key }, signal));
		},
	});

	pi.registerTool({
		name: reinforce,
		label: "反馈辞海回忆",
		description: reinforceDescription,
		loadMode: "essential",
		defaultInactive: true,
		approval: "write",
		parameters: z
			.object({
				dimension,
				left: coordinate,
				top: coordinate,
				right: coordinate,
				bottom: coordinate,
			})
			.strict(),
		async execute(_id, { dimension, left, top, right, bottom }, signal, _onUpdate, ctx) {
			check(ctx);
			const revision = wordsea.revision(ctx);
			if (!revision) throw new Error("当前会话还没有辞海记忆图");
			return receipt(
				await wordsea.run("reinforce", { revision, dimension, box: [left, top, right, bottom] }, signal),
			);
		},
	});

	pi.registerTool({
		name: correct,
		label: "修正与召回辞海记忆",
		description: correctDescription,
		loadMode: "essential",
		defaultInactive: true,
		approval: "write",
		parameters: z
			.object({
				action: z.enum(["recall", "update"]).describe(correctParamDocs.action),
				target_id: z.string().trim().describe(correctParamDocs.target_id).optional(),
				query: z.string().trim().describe(correctParamDocs.query).optional(),
				text: z.string().trim().describe(correctParamDocs.text).optional(),
				description: z.string().trim().describe(correctParamDocs.description).optional(),
				color: z
					.string()
					.regex(/^#[0-9a-fA-F]{6}$/)
					.describe(correctParamDocs.color)
					.optional(),
				time: z
					.object({
						start: z.string().describe(correctParamDocs.time.start).optional(),
						end: z.string().describe(correctParamDocs.time.end).optional(),
						depth: unit.describe(correctParamDocs.time.depth).optional(),
					})
					.strict()
					.optional(),
				goodness: z
					.object({
						value: unit.describe(correctParamDocs.goodness.value).optional(),
						depth: unit.describe(correctParamDocs.goodness.depth).optional(),
					})
					.strict()
					.optional(),
				relationship: z
					.object({
						value: unit.describe(correctParamDocs.relationship.value).optional(),
						depth: unit.describe(correctParamDocs.relationship.depth).optional(),
					})
					.strict()
					.optional(),
				memberships: z
					.object({
						time: ids.describe(correctParamDocs.memberships.time),
						goodness: ids.describe(correctParamDocs.memberships.goodness),
						relationship: ids.describe(correctParamDocs.memberships.relationship),
					})
					.strict()
					.optional(),
			})
			.strict(),
		async execute(_id, params, signal, _onUpdate, ctx) {
			check(ctx);
			if (params.action === "recall") {
				return receipt(
					await wordsea.run("recall", { query_text: params.query, target_id: params.target_id }, signal),
				);
			}
			if (params.action === "update") {
				if (!params.target_id) throw new Error("修正更新时必须提供 target_id");
				return receipt(
					await wordsea.run(
						"update",
						{
							id: params.target_id,
							text: params.text,
							description: params.description,
							color: params.color,
							time: params.time,
							goodness: params.goodness,
							relationship: params.relationship,
							memberships: params.memberships,
						},
						signal,
					),
				);
			}
			throw new Error("未知的操作类型");
		},
	});

	const names = [remember, reinforce, correct];
	return {
		async setEnabled(enabled: boolean) {
			const active = pi.getActiveTools().filter(name => !names.includes(name));
			await pi.setActiveTools(enabled ? [...active, ...names] : active);
		},
	};
}
