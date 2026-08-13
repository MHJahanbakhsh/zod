import type * as core from "../core/index.js";

/** Thrown when a reference cycle closes through a transform. */
export class ZodCyclicError extends Error {
  constructor() {
    super(
      `Encountered a reference cycle that closes through a transform. The transformed value doesn't exist yet when the cycle closes, so the output can't mirror the input graph.`
    );
    this.name = "ZodCyclicError";
  }
}

interface MemoEntry {
  value: unknown;
  /** Stays `null` while the node is still on the parse stack. */
  issues: core.$ZodRawIssue[] | null;
}

interface MemoState {
  bySchema: Map<core.$ZodType, Map<object, MemoEntry>>;
  /** Output nodes a back-edge resolved to while they were still in progress, so
   * a transform can reject a cycle that closes through it. */
  pending: Set<object> | undefined;
}

/** Per-parse state, hung off the context object that every schema in one parse
 * call already shares. */
const STATE = "~cycles";
type WithState = { [STATE]?: MemoState };

const EMPTY_ISSUES: core.$ZodRawIssue[] = [];

const recursionCache: WeakMap<object, boolean> = /*@__PURE__*/ new WeakMap();

/** True when this schema's subtree contains a reference cycle, so one parse can
 * re-enter the same schema node. Resolved once per schema, on first parse. */
function isRecursive(inst: core.$ZodType, stack: Set<object>): boolean {
  const cached = recursionCache.get(inst);
  if (cached !== undefined) return cached;
  // Reached from inside its own subtree: the graph is cyclic. Not cached — this
  // answer is relative to the walk in progress.
  if (stack.has(inst)) return true;
  stack.add(inst);

  let result = false;
  const check = (child: any) => {
    if (!result && child?._zod && isRecursive(child, stack)) result = true;
  };

  const def = inst._zod.def as any;
  if (def.type === "lazy") {
    check((inst as any)._zod.innerType);
  } else {
    // `def.shape` is redefined as a non-enumerable accessor, so `for...in` misses it.
    const shape = def.shape;
    if (shape) for (const key in shape) check(shape[key]);
    for (const key in def) {
      const value = def[key];
      if (!value || typeof value !== "object") continue;
      if (value._zod) check(value);
      else if (Array.isArray(value)) for (const el of value) check(el);
    }
  }

  stack.delete(inst);
  recursionCache.set(inst, result);
  return result;
}

function bucket(state: MemoState, inst: core.$ZodType): Map<object, MemoEntry> {
  let byInput = state.bySchema.get(inst);
  if (!byInput) {
    byInput = new Map();
    state.bySchema.set(inst, byInput);
  }
  return byInput;
}

/**
 * Installs cycle support on one container instance.
 *
 * Two halves. The memoizer core calls at allocation time registers the object
 * the container is about to build into, so a reference back to the same input
 * resolves to the real output and there is nothing to copy afterwards. The
 * `run` wrapper does the lookup: on a repeat visit it returns without ever
 * reaching core, which is also what keeps the node's checks from running a
 * second time against a half-built value.
 *
 * A schema that cannot re-enter itself disarms both on its first parse — the
 * wrapper puts the original `run` back, and `alloc` becomes a single field read.
 */
interface Memoizer extends core.$ZodMemoizer {
  armed: boolean | undefined;
  /** Handed over by the wrapper immediately before it delegates to core, so
   * `alloc` doesn't repeat the lookup the wrapper just did. `alloc` consumes it
   * synchronously at the top of the container's parse, before any child runs. */
  bucket: Map<object, MemoEntry> | undefined;
}

/**
 * Hands core the memoizer. Must run before the container's `init`, which reads
 * it once and closes over it — so a schema that never gets one emits exactly
 * the code it does today.
 */
export function provide(inst: core.$ZodType): void {
  const m: Memoizer = {
    armed: undefined,
    bucket: undefined,
    alloc(_inst, payload, empty, _ctx) {
      const b = m.bucket;
      if (!b) return empty;
      m.bucket = undefined;
      b.set(payload.value as object, { value: empty, issues: null });
      return empty;
    },
  };
  inst._zod.memoizer = m;
}

/**
 * Wraps `run` to do the lookup. Must run after the container's `init`, because
 * core assigns `run` from a deferred of its own and would otherwise replace this.
 *
 * On a repeat visit this returns without ever reaching core, which is also what
 * keeps the node's checks from running a second time against a half-built value.
 * A schema that cannot re-enter itself disarms both halves on its first parse:
 * the original `run` goes back, and `alloc` becomes a single field read.
 */
export function arm(inst: core.$ZodType): void {
  const m = inst._zod.memoizer as Memoizer;

  inst._zod.deferred ??= [];
  inst._zod.deferred.push(() => {
    const base = inst._zod.run;

    inst._zod.run = (payload, ctx) => {
      if (m.armed === undefined) {
        m.armed = isRecursive(inst, new Set());
        if (!m.armed) {
          inst._zod.run = base;
          return base(payload, ctx);
        }
      }

      const input = payload.value;
      if (input === null || typeof input !== "object") return base(payload, ctx);

      let state = (ctx as WithState)[STATE];
      if (!state) {
        state = { bySchema: new Map(), pending: undefined };
        (ctx as WithState)[STATE] = state;
      }

      const byInput = bucket(state, inst);
      const hit = byInput.get(input);
      if (hit) {
        payload.value = hit.value;
        if (hit.issues) {
          // A finished node reached again through a shared reference reports the
          // same issues at this position.
          payload.issues.push(...hit.issues);
        } else {
          // A back-edge into a node still on the stack reports nothing here.
          state.pending ??= new Set();
          state.pending.add(hit.value as object);
        }
        return payload;
      }

      m.bucket = byInput;
      const result = base(payload, ctx);
      m.bucket = undefined;

      // The entry is looked up rather than carried: a nested node of this same
      // schema shares this memoizer and would clobber anything stashed on it.
      // Written out twice so the sync path allocates no closure — it runs once
      // per node, and capturing `byInput`/`input` there dominated everything else.
      if (result instanceof Promise) {
        return result.then((r) => {
          const entry = byInput.get(input);
          if (entry) entry.issues = r.issues.length ? r.issues.slice() : EMPTY_ISSUES;
          return r;
        });
      }
      const entry = byInput.get(input);
      if (entry) entry.issues = result.issues.length ? result.issues.slice() : EMPTY_ISSUES;
      return result;
    };
  });
}

/** True when this value is an output node some back-edge is still waiting on. */
export function isPending(ctx: object, value: unknown): boolean {
  const pending = (ctx as WithState)[STATE]?.pending;
  return pending !== undefined && value !== null && typeof value === "object" && pending.has(value);
}
