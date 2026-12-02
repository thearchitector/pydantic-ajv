import type Ajv from "ajv";

/** Adds the keywords pydantic-ajv exports to an Ajv instance, and returns it. */
export function addKeywords<T extends Pick<Ajv, "addKeyword" | "compile">>(ajv: T): T;
