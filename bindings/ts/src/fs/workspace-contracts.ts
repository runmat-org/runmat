//! Validation at the untrusted filesystem transport boundary.
import { z } from "zod";
import type { WorkspacePublicationOutcome } from "../generated/fea-workspace-contracts.js";

const byte = z.number().int().min(0).max(255);
export const workspaceRevisionSchema = z.tuple([
  byte, byte, byte, byte, byte, byte, byte, byte,
  byte, byte, byte, byte, byte, byte, byte, byte,
  byte, byte, byte, byte, byte, byte, byte, byte,
  byte, byte, byte, byte, byte, byte, byte, byte,
]);
const revision = workspaceRevisionSchema;
const id = z.tuple([
  byte, byte, byte, byte, byte, byte, byte, byte,
  byte, byte, byte, byte, byte, byte, byte, byte,
]);
const receipt = z.object({ id, revision }).strict();

export const workspacePublicationOutcomeSchema = z.discriminatedUnion("type", [
  z.object({ type: z.literal("published"), receipt }).strict(),
  z.object({ type: z.literal("committed_pending_recovery"), receipt }).strict(),
  z.object({ type: z.literal("durability_indeterminate"), receipt }).strict(),
  z.object({ type: z.literal("conflict"), current: revision }).strict(),
  z.object({ type: z.literal("id_reused") }).strict(),
]) satisfies z.ZodType<WorkspacePublicationOutcome>;
