import { z } from "zod";

export const LINES = [
  "general_liability",
  "tech_eo",
  "cyber",
  "dno",
  "epl",
  "auto",
  "workers_comp",
  "umbrella",
] as const;

export const ENDORSEMENTS = [
  "additional_insured",
  "waiver_of_subrogation",
  "primary_noncontributory",
] as const;

// The policy arrives structured when it comes from an existing policy system,
// so only the client contract needs AI extraction.
export const PolicySchema = z.object({
  policy_number: z.string().min(1),
  carrier: z.object({
    name: z.string().min(1),
    am_best_rating: z.string().nullable().default(null), // null = unrated (e.g. a risk retention group); "A-" or "A- VIII"
    am_best_size: z.string().regex(/^[IVX]{1,4}$/).optional(), // financial size class, e.g. "VIII"
    admitted: z.boolean(),
    admitted_states: z.array(z.string().length(2)).optional(), // ["NY", "NJ"]
    risk_retention_group: z.boolean().optional(), // omitted = inferred from the carrier name
  }),
  notice_of_cancellation_days: z.number().int().nonnegative().optional(),
  coverages: z
    .array(
      z.object({
        line: z.enum(LINES),
        per_occurrence: z.number().nonnegative().optional(),
        per_claim: z.number().nonnegative().optional(),
        statutory: z.boolean().optional(),
        aggregate: z.number().nonnegative().optional(),
        form: z.string().optional(),
        endorsements: z.array(z.enum(ENDORSEMENTS)).default([]),
      }),
    )
    .min(1),
});

export const CreateReviewSchema = z.object({
  contract_text: z.string().min(20).max(200_000),
  policy: z.union([PolicySchema, z.array(PolicySchema).min(1).max(30)]),
  customer_ref: z.string().optional(),
});

export const FeedbackSchema = z.object({
  finding_id: z.string().uuid(),
  corrected_status: z.enum(["met", "not_met", "needs_human"]),
  note: z.string().max(2000).optional(),
  reviewer: z.string().max(200).optional(),
});

// POST /reviews/:id/resume — the reviewer's answers to a paused review
export const ResumeSchema = z.object({
  answers: z
    .array(
      z.object({
        index: z.number().int().nonnegative(),
        decision: z.enum(["met", "not_met", "needs_human", "not_a_requirement"]),
        reading: z.enum(["main", "evaluator", "rules"]).optional(),
        note: z.string().max(2000).optional(),
      }),
    )
    .min(1)
    .max(200),
  reviewer: z.string().max(200).optional(),
});
