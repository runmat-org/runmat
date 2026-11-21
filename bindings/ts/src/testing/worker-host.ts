import type {
  ClassGroupExecution,
  FrozenTestSubmission,
  RunMatTestSession,
  WorkerSpawnInput,
  WorkerExecution
} from "./types.js";

interface HostRequest {
  id: number;
  type: "install" | "execute" | "cancel" | "executeClassGroup" | "cancelClassGroup" | "shutdown";
  payload?: unknown;
}

interface HostResponse {
  id: number;
  ok: boolean;
  value?: unknown;
  error?: string;
}

export interface TestWorkerHostOptions {
  createSession(
    input: WorkerSpawnInput
  ): Promise<RunMatTestSession> | RunMatTestSession;
}

export interface TestWorkerScope {
  addEventListener(
    type: "message",
    listener: (event: MessageEvent<HostRequest>) => void
  ): void;
  postMessage(message: HostResponse): void;
}

type ActiveExecution =
  | { kind: "attempt"; receipt: Promise<WorkerExecution> }
  | { kind: "classGroup"; groupId: string; attempt: number; receipt: Promise<ClassGroupExecution> };

/**
 * Installs the deliberately small child-worker protocol. This code owns
 * transport and session lifetime only; Rust owns scheduling and semantics.
 */
export function installRunMatTestWorkerHost(
  scope: TestWorkerScope,
  options: TestWorkerHostOptions
): void {
  let session: RunMatTestSession | undefined;
  let submission: FrozenTestSubmission | undefined;
  let active: ActiveExecution | undefined;
  let installing = false;

  scope.addEventListener("message", (event: MessageEvent<HostRequest>) => {
    const request = event.data;
    void respond(request.id, async () => {
      switch (request.type) {
        case "install": {
          if (installing || active) throw new Error("test worker is busy");
          installing = true;
          const previous = session;
          session = undefined;
          submission = undefined;
          const frozen = request.payload as WorkerSpawnInput;
          let replacement: RunMatTestSession | undefined;
          try {
            previous?.dispose?.();
            replacement = await options.createSession(frozen);
            if (frozen.projectHandoff !== undefined) {
              await replacement.installProjectHandoff?.(frozen.projectHandoff);
            }
            submission = deepFreeze(structuredClone({
              plan: frozen.plan,
              snapshot: frozen.snapshot
            }));
            session = replacement;
            return null;
          } catch (error) {
            replacement?.dispose?.();
            throw error;
          } finally {
            installing = false;
          }
        }
        case "execute": {
          if (!session || !submission) {
            throw new Error("test worker has no installed frozen submission");
          }
          if (active) throw new Error("test worker is already executing");
          const input = request.payload as {
            testId: string;
            attempt: number;
          };
          const receipt = session.executeTestAttempt({
            plan: submission.plan,
            snapshot: submission.snapshot,
            testId: input.testId,
            attempt: input.attempt
          });
          active = { kind: "attempt", receipt };
          try {
            return await receipt;
          } finally {
            active = undefined;
          }
        }
        case "executeClassGroup": {
          if (!session || !submission) {
            throw new Error("test worker has no installed frozen submission");
          }
          if (active) throw new Error("test worker is already executing");
          if (!session.executeTestClassGroup) {
            throw new Error("the installed test worker cannot execute a class fixture group");
          }
          const input = classGroupInput(request.payload);
          const receipt = session.executeTestClassGroup({ ...submission, ...input });
          active = { kind: "classGroup", ...input, receipt };
          try {
            return await receipt;
          } finally {
            active = undefined;
          }
        }
        case "cancel": {
          if (active?.kind === "classGroup") {
            throw new Error("a per-test cancellation cannot cancel a class fixture group");
          }
          session?.cancelExecution();
          return active ? await active.receipt : null;
        }
        case "cancelClassGroup": {
          if (active?.kind !== "classGroup") return null;
          const input = request.payload;
          const { groupId, attempt } = classGroupInput(input);
          if (typeof input !== "object" || input === null ||
              !("runId" in input) || typeof input.runId !== "string" ||
              input.runId !== submission?.plan.run_id || groupId !== active.groupId ||
              attempt !== active.attempt) {
            throw new Error("class fixture cancellation targeted a different execution");
          }
          session?.cancelExecution();
          return await active.receipt;
        }
        case "shutdown": {
          if (installing || active) throw new Error("test worker is busy");
          session?.dispose?.();
          session = undefined;
          submission = undefined;
          return null;
        }
      }
    });
  });

  async function respond(id: number, operation: () => Promise<unknown>): Promise<void> {
    try {
      const value = await operation();
      scope.postMessage({ id, ok: true, value } satisfies HostResponse);
    } catch (error) {
      scope.postMessage({
        id,
        ok: false,
        error: error instanceof Error ? error.message : String(error)
      } satisfies HostResponse);
    }
  }
}

function classGroupInput(input: unknown): { groupId: string; attempt: number } {
  if (typeof input !== "object" || input === null ||
      !("groupId" in input) || typeof input.groupId !== "string" || input.groupId.length === 0 ||
      !("attempt" in input) || typeof input.attempt !== "number" ||
      !Number.isSafeInteger(input.attempt) || input.attempt < 1 || input.attempt > 0xffffffff) {
    throw new Error("class fixture execution requires an exact group and positive attempt");
  }
  return { groupId: input.groupId, attempt: input.attempt };
}

function deepFreeze<T>(value: T): T {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const nested of Object.values(value as Record<string, unknown>)) {
      deepFreeze(nested);
    }
  }
  return value;
}
