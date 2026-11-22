import { expect, it, vi } from "vitest";

import { installRunMatTestWorkerHost } from "./worker-host.js";
import type { TestWorkerScope } from "./worker-host.js";
import type { ClassGroupExecution, TestClassGroupInput } from "./types.js";

it("uses the installed frozen source and cancels only the exact class execution", async () => {
  let listener: Parameters<TestWorkerScope["addEventListener"]>[1];
  let finishInstall!: () => void;
  const installation = new Promise<void>((resolve) => { finishInstall = resolve; });
  const responses: unknown[] = [];
  let responseReady!: () => void;
  const response = () => new Promise<void>((resolve) => { responseReady = resolve; });
  const execute = vi.fn(async () => ({ result: {}, events: [] }));
  const groupReceipt: ClassGroupExecution = {
    runId: "selected-run", groupId: "owned-group", attempt: 2,
    results: [], events: [], coverage: []
  };
  let settleGroup!: (value: ClassGroupExecution) => void;
  const holdGroup = new Promise<ClassGroupExecution>((resolve) => { settleGroup = resolve; });
  const executeTestClassGroup = vi.fn((_input: TestClassGroupInput) => holdGroup);
  const cancelExecution = vi.fn(() => { settleGroup(groupReceipt); });
  const install = vi.fn(() => installation);
  const dispose = vi.fn();
  installRunMatTestWorkerHost({
    addEventListener: (_type, callback) => { listener = callback; },
    postMessage: (value) => { responses.push(value); responseReady(); }
  }, {
    createSession: () => ({
      prepareTests: vi.fn(), executeTestAttempt: execute,
      executeTestClassGroup, installProjectHandoff: install, cancelExecution, dispose
    })
  });
  const plan = { run_id: "selected-run" }, snapshot = { name: "snapshot" };
  const installed = response();
  listener!({ data: { id: 1, type: "install", payload: {
    plan, snapshot, isolation: "worker", projectHandoff: { graph: "frozen" },
    filesystemSnapshot: [{ path: "/test.m", bytes: new Uint8Array([1]) }]
  } } } as MessageEvent);
  await vi.waitFor(() => expect(install).toHaveBeenCalledOnce());
  expect(responses).toEqual([]);
  finishInstall();
  await installed;
  expect(responses).toEqual([{ id: 1, ok: true, value: null }]);
  const completed = response();
  listener!({ data: { id: 2, type: "execute", payload: { testId: "test", attempt: 1 } } } as MessageEvent);
  await completed;
  expect(execute).toHaveBeenCalledWith({ plan, snapshot, testId: "test", attempt: 1 });
  listener!({ data: { id: 3, type: "executeClassGroup", payload: {
    groupId: "owned-group", attempt: 2, plan: { run_id: "foreign-run" }
  } } } as MessageEvent);
  expect(executeTestClassGroup).toHaveBeenCalledWith({ plan, snapshot, groupId: "owned-group", attempt: 2 });
  expect(Object.isFrozen(executeTestClassGroup.mock.calls[0]?.[0]?.plan)).toBe(true);
  const overlapping = response();
  listener!({ data: { id: 4, type: "execute", payload: { testId: "test", attempt: 1 } } } as MessageEvent);
  await overlapping;
  expect(responses.at(-1)).toMatchObject({ id: 4, ok: false });
  const staleCancel = response();
  listener!({ data: { id: 5, type: "cancelClassGroup", payload: {
    runId: "selected-run", groupId: "owned-group", attempt: 1
  } } } as MessageEvent);
  await staleCancel;
  expect(responses.at(-1)).toMatchObject({ id: 5, ok: false });
  expect(cancelExecution).not.toHaveBeenCalled();
  listener!({ data: { id: 6, type: "cancelClassGroup", payload: {
    runId: "selected-run", groupId: "owned-group", attempt: 2
  } } } as MessageEvent);
  await vi.waitFor(() => {
    expect(responses).toContainEqual({ id: 3, ok: true, value: groupReceipt });
    expect(responses).toContainEqual({ id: 6, ok: true, value: groupReceipt });
  });
  expect(cancelExecution).toHaveBeenCalledOnce();
  install.mockRejectedValueOnce(new Error("project installation rejected"));
  const rejected = response();
  listener!({ data: { id: 7, type: "install", payload: {
    plan, snapshot, isolation: "worker", projectHandoff: { graph: "rejected" }
  } } } as MessageEvent);
  await rejected;
  expect(responses.at(-1)).toEqual({ id: 7, ok: false, error: "project installation rejected" });
  expect(dispose).toHaveBeenCalledTimes(2);
  const staleAttempt = response();
  listener!({ data: { id: 8, type: "execute", payload: { testId: "test", attempt: 1 } } } as MessageEvent);
  await staleAttempt;
  expect(responses.at(-1)).toEqual({ id: 8, ok: false, error: "test worker has no installed frozen submission" });
  expect(execute).toHaveBeenCalledOnce();
});
