import { describe, expect, it, vi, afterEach } from "vitest";
import * as defaultFs from "./fs/default.js";
import { streamedWorkspaceSchemas } from "./fs/workspace-streamed-contracts.js";
import {
  __internals,
  executeProgramArtifact,
  initRunMat,
  RunMatExecutionError,
  renderFigureImage,
  exportFigureScene,
  importFigureScene,
  importFigureSceneFromPath,
  exportWorkspaceState,
  importWorkspaceState,
  resetPlotState,
  configurePlotSurfaceViewer,
  plotSurfaceAntialiasingModes,
  handlePlotSurfaceEvent,
  resolveRunmatConfig,
  patchRunmatConfig,
  migrateLegacyRunmatConfig,
  migrateLegacyRunmatConfigInto,
  createWorkspaceHoverProvider,
  createFusionPlanAdapter,
  decodePackageLock,
  encodePackageLock,
  handoffFromFrozenProject,
  FEA_ARTIFACT_MANIFEST_KIND,
  FEA_DATASET_ARTIFACT_KIND,
  FEA_DIAGNOSTICS_ARTIFACT_KIND,
  FEA_DIAGNOSTICS_SCHEMA_VERSION,
  FEA_FIELD_DEFAULT_MATERIALIZE_LIMIT,
  FEA_FIELD_DEFAULT_PAGE_SIZE,
  FEA_FIELD_BINDINGS_ARTIFACT_KIND,
  FEA_FIELD_BINDINGS_SCHEMA_VERSION,
  FEA_OBJECT_ARTIFACT_METADATA_SCHEMA_VERSION,
  FEA_RUN_DATASET_KIND,
  FEA_RUN_DATASET_SCHEMA_VERSION,
  type RunMatSessionHandle,
  type RunInputSelection,
  type AppGraphicsInputEvent,
  type AppGraphicsEditorEvent,
  type InputDialogHandler,
  type ListDialogHandler,
  type ClipboardHandler,
  type ExternalWebHandler,
  type QuestionDialogHandler,
  type RunMatFilesystemProvider,
  type ExecuteRequest,
  type ExecuteResult,
  type GpuStatus,
  type SessionStats,
  type InputRequest,
  type FeaSourceCheckResult,
  type FeaPublicationRecorder,
  setSignalTraceHandler,
  withSignalTrace
} from "./index.js";

const defaultStats: SessionStats = {
  totalExecutions: 0,
  jitCompiled: 0,
  interpreterFallback: 0,
  totalExecutionTimeMs: 0,
  averageExecutionTimeMs: 0
};

describe("FEA runtime contracts", () => {
  it("exports Rust-generated analysis artifact constants", () => {
    expect(FEA_RUN_DATASET_SCHEMA_VERSION).toBe(1);
    expect(FEA_FIELD_BINDINGS_SCHEMA_VERSION).toBe(1);
    expect(FEA_DIAGNOSTICS_SCHEMA_VERSION).toBe(1);
    expect(FEA_OBJECT_ARTIFACT_METADATA_SCHEMA_VERSION).toBe(1);
    expect(FEA_RUN_DATASET_KIND).toBe("finite_element_run_dataset");
    expect(FEA_DATASET_ARTIFACT_KIND).toBe("finite_element_dataset");
    expect(FEA_FIELD_BINDINGS_ARTIFACT_KIND).toBe("finite_element_field_bindings");
    expect(FEA_DIAGNOSTICS_ARTIFACT_KIND).toBe("finite_element_diagnostics");
    expect(FEA_ARTIFACT_MANIFEST_KIND).toBe("finite_element_artifact_manifest");
    expect(FEA_FIELD_DEFAULT_PAGE_SIZE).toBe(4096);
    expect(FEA_FIELD_DEFAULT_MATERIALIZE_LIMIT).toBe(256);
  });

});

function createExecuteResult(overrides: Partial<ExecuteResult> = {}): ExecuteResult {
  return {
    ...baseExecuteResult,
    ...overrides,
    workspace: overrides.workspace ?? baseExecuteResult.workspace
  };
}

function createSessionHandleMock(
  overrides: Partial<RunMatSessionHandle> = {}
): RunMatSessionHandle {
  const stub: Partial<RunMatSessionHandle> = {
    execute: vi.fn(async () => baseExecuteResult),
    resetSession: vi.fn(async () => {}),
    stats: vi.fn(async () => ({ ...defaultStats })),
    clearWorkspace: vi.fn(),
    dispose: vi.fn(),
    telemetryConsent: vi.fn(() => true),
    memoryUsage: vi.fn(async () => ({ bytes: 0, pages: 0 })),
    telemetryClientId: vi.fn(() => undefined),
    gpuStatus: vi.fn(() => ({ requested: false, active: false })),
    cancelExecution: vi.fn(),
    setInputHandler: vi.fn(async () => {}),
    materializeVariable: vi.fn(async () => undefined),
    setFusionPlanEnabled: vi.fn(),
    ...overrides
  };
  return stub as RunMatSessionHandle;
}

function createHoverHarness(
  options: { session?: RunMatSessionHandle; word?: string } = {}
): {
  controller: ReturnType<typeof createWorkspaceHoverProvider>;
  provider: { provideHover: (model: any, position: any) => Promise<any> | any };
  model: { getWordAtPosition: () => { word: string } | null };
  position: { lineNumber: number; column: number };
} {
  let providerImpl: { provideHover: (model: any, position: any) => Promise<any> | any } | undefined;
  const monacoStub = {
    languages: {
      registerHoverProvider: vi.fn((_language: string, provider) => {
        providerImpl = provider;
        return { dispose: vi.fn() };
      })
    }
  };
  const controller = createWorkspaceHoverProvider({
    monaco: monacoStub,
    language: "matlab",
    session: options.session
  });
  const word = options.word ?? "A";
  const model = {
    getWordAtPosition: () => ({ word })
  };
  const position = { lineNumber: 1, column: 1 };
  if (!providerImpl) {
    throw new Error("Hover provider was not registered");
  }
  return { controller, provider: providerImpl, model, position };
}

describe("coerceFigureError", () => {
  it("wraps structured payloads", () => {
    const payload = {
      code: "InvalidHandle",
      message: "figure missing",
      handle: 7
    };
    const err = __internals.coerceFigureError(payload);
    expect(err.code).toBe("InvalidHandle");
    expect(err.handle).toBe(7);
    expect(err.message).toBe("figure missing");
  });

  it("defaults unknown errors to code 'Unknown'", () => {
    const original = new Error("boom");
    const err = __internals.coerceFigureError(original);
    expect(err.code).toBe("Unknown");
    expect(err.message).toBe("boom");
  });

  it("preserves render failure details", () => {
    const payload = {
      code: "RenderFailure",
      message: "snapshot failed",
      details: "adapter unavailable"
    };
    const err = __internals.coerceFigureError(payload);
    expect(err.code).toBe("RenderFailure");
    expect(err.details).toBe("adapter unavailable");
  });
});

type NativeModule = Parameters<typeof __internals.setNativeModuleOverride>[0];

interface NativeSession {
  executeRequest(request: ExecuteRequest): ExecuteResult;
  resetSession(): void;
  stats(): SessionStats;
  clearWorkspace(): void;
  exportWorkspaceState?: (includeVariables?: string) => Promise<Uint8Array | null>;
  importWorkspaceState?: (state: Uint8Array) => boolean;
  telemetryConsent(): boolean;
  telemetryClientId?: () => string | undefined;
  memoryUsage?: () => { bytes: number; pages: number };
  gpuStatus(): GpuStatus;
  cancelExecution?: () => void;
  attachGraphicsSurface?: (surface: number) => void;
  reserveAppGraphicsSurface?: (surface: number) => void;
  setAppGraphicsSurfaceOpener?: (opener: import("./index.js").AppGraphicsSurfaceOpener) => void;
  setMultiAppGraphicsSurfaceOpener?: (opener: import("./index.js").AppGraphicsSurfaceOpener) => void;
  setStagedAppEditorSurfaceOpener?: (opener: import("./index.js").AppGraphicsSurfaceOpener) => void;
  detachGraphicsSurface?: () => void;
  retireAppGraphicsSurface?: (surface: number, epoch: number) => void;
  captureAppGraphicsPointerEpoch?: (surface: number) => number;
  handleAppGraphicsPointer?: (surface: number, epoch: number, event: AppGraphicsInputEvent) => Promise<boolean>;
  captureActiveAppGraphicsPointerSelection?: (surface: number) => { runGeneration: number; surfaceEpoch: number };
  handleActiveAppGraphicsPointer?: (surface: number, generation: number, epoch: number, event: AppGraphicsInputEvent) => Promise<boolean>;
  beginAppGraphicsEditor?: (surface: number, epoch: number, x: number, y: number) => unknown;
  handleAppGraphicsEditor?: (surface: number, epoch: number, focus: number, event: AppGraphicsEditorEvent) => Promise<unknown>;
  beginActiveAppGraphicsEditor?: (surface: number, run: number, epoch: number, x: number, y: number) => unknown;
  handleActiveAppGraphicsEditor?: (surface: number, run: number, epoch: number, focus: number, event: AppGraphicsEditorEvent) => Promise<unknown>;
  openAppEditorContext?: (surface: number, epoch: number, focus: number, trigger: import("./index.js").AppEditorContextTrigger) => Promise<unknown>;
  openActiveAppEditorContext?: (surface: number, run: number, epoch: number, focus: number, trigger: import("./index.js").AppEditorContextTrigger) => Promise<unknown>;
  setInputHandler?: (handler: ((req: InputRequest) => unknown) | null) => void;
  setInputDialogHandler?: (handler: InputDialogHandler | null) => void;
  setListDialogHandler?: (handler: ListDialogHandler | null) => void;
  setClipboardHandler?: (handler: ClipboardHandler | null) => void;
  setPropertyInspectorHandler?: (handler: import("./index.js").PropertyInspectorHandler | null) => void;
  applyPropertyInspectorEdit?: (property: string, value: import("./index.js").PropertyInspectorValue) => Promise<import("./index.js").PropertyInspectorRow[]>;
  setExternalWebHandler?: (handler: ExternalWebHandler | null) => void;
  setQuestionDialogHandler?: (handler: QuestionDialogHandler | null) => void;
  setLanguageCompat?: (mode: string) => void;
  setErrorNamespace?: (namespace: string) => void;
  installProjectHandoff?: (handoff: unknown) => unknown;
  clearProjectHandoff?: () => void;
  projectRevision?: () => unknown | null;
  checkFeaSource?: (path: string) => FeaSourceCheckResult | Promise<FeaSourceCheckResult>;
}

const baseExecuteResult: ExecuteResult = {
  flow: { kind: "no-value" },
  executionTimeMs: 0,
  usedJit: false,
  stdout: [],
  workspace: { full: false, version: 0, values: [], removals: [] },
  figuresTouched: [],
  warnings: [],
  stdinEvents: []
};

function createMockNativeSession(overrides: Partial<NativeSession> = {}): NativeSession {
  return {
    executeRequest: () => baseExecuteResult,
    resetSession: () => {},
    stats: () => ({
      totalExecutions: 0,
      jitCompiled: 0,
      interpreterFallback: 0,
      totalExecutionTimeMs: 0,
      averageExecutionTimeMs: 0
    }),
    clearWorkspace: () => {},
    telemetryConsent: () => true,
    telemetryClientId: () => undefined,
    memoryUsage: () => ({ bytes: 0, pages: 0 }),
    gpuStatus: () => ({ requested: false, active: false }),
    ...overrides
  };
}

function createFsProviderStub(): RunMatFilesystemProvider {
  return {
    readFile: () => new Uint8Array(),
    writeFile: () => {},
    removeFile: () => {},
    metadata: () => ({ fileType: "file", len: 0, readonly: false }),
    readDir: () => []
  };
}

describe("initRunMat wiring", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("selects graphics only by explicit session attachment and propagates refusal", async () => {
    const executeRequest = vi.fn(createMockNativeSession().executeRequest);
    const attachGraphicsSurface = vi.fn();
    const reserveAppGraphicsSurface = vi.fn();
    const setAppGraphicsSurfaceOpener = vi.fn();
    const setMultiAppGraphicsSurfaceOpener = vi.fn();
    const setStagedAppEditorSurfaceOpener = vi.fn();
    const detachGraphicsSurface = vi.fn();
    const retireAppGraphicsSurface = vi.fn();
    const captureAppGraphicsPointerEpoch = vi.fn().mockReturnValueOnce(31).mockReturnValueOnce(32);
    const handleAppGraphicsPointer = vi.fn().mockResolvedValue(false);
    const captureActiveAppGraphicsPointerSelection = vi.fn()
      .mockReturnValueOnce({ runGeneration: 17, surfaceEpoch: 32 })
      .mockReturnValueOnce({ runGeneration: 18, surfaceEpoch: 32 });
    const handleActiveAppGraphicsPointer = vi.fn();
    const focus = { generation: 9, bounds: [1, 2, 20, 30], value: "old", placeholder: "Input" };
    const beginAppGraphicsEditor = vi.fn().mockReturnValue(focus);
    const beginActiveAppGraphicsEditor = vi.fn().mockReturnValue(focus);
    const handleAppGraphicsEditor = vi.fn().mockResolvedValue("committed");
    const handleActiveAppGraphicsEditor = vi.fn().mockResolvedValue("draftObserved");
    const openAppEditorContext = vi.fn();
    const openActiveAppEditorContext = vi.fn();
    const native = createMockNativeSession({
      executeRequest,
      attachGraphicsSurface,
      reserveAppGraphicsSurface,
      setAppGraphicsSurfaceOpener,
      setMultiAppGraphicsSurfaceOpener,
      setStagedAppEditorSurfaceOpener,
      detachGraphicsSurface,
      retireAppGraphicsSurface,
      captureAppGraphicsPointerEpoch,
      handleAppGraphicsPointer,
      captureActiveAppGraphicsPointerSelection,
      handleActiveAppGraphicsPointer,
      beginAppGraphicsEditor,
      beginActiveAppGraphicsEditor,
      handleAppGraphicsEditor,
      handleActiveAppGraphicsEditor,
      openAppEditorContext,
      openActiveAppEditorContext,
    });
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => native,
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    expect(attachGraphicsSurface).not.toHaveBeenCalled();
    expect(reserveAppGraphicsSurface).not.toHaveBeenCalled();
    const mount = { surfaceId: 9, published: vi.fn() };
    const opener = vi.fn().mockResolvedValue(mount);
    await session.setAppGraphicsSurfaceOpener!(opener);
    expect(opener).not.toHaveBeenCalled();
    expect(setAppGraphicsSurfaceOpener).toHaveBeenCalledWith(opener);
    const signal = new AbortController().signal;
    await expect(setAppGraphicsSurfaceOpener.mock.calls[0]?.[0](signal)).resolves.toBe(mount);
    expect(opener).toHaveBeenCalledWith(signal);
    expect(setMultiAppGraphicsSurfaceOpener).not.toHaveBeenCalled();
    await session.setAppGraphicsSurfaceOpener!(opener, { multiple: true });
    expect(setMultiAppGraphicsSurfaceOpener).toHaveBeenCalledWith(opener);
    expect(setAppGraphicsSurfaceOpener).toHaveBeenCalledTimes(1);
    native.retireAppGraphicsSurface = undefined;
    await session.setAppGraphicsSurfaceOpener!(opener, { multiple: true });
    expect(setAppGraphicsSurfaceOpener).toHaveBeenCalledTimes(2);
    expect(setMultiAppGraphicsSurfaceOpener).toHaveBeenCalledTimes(1);
    expect(setStagedAppEditorSurfaceOpener).not.toHaveBeenCalled();
    native.retireAppGraphicsSurface = retireAppGraphicsSurface;
    await session.setStagedAppEditorSurfaceOpener!(opener);
    expect(setStagedAppEditorSurfaceOpener).toHaveBeenCalledTimes(1);
    expect(setStagedAppEditorSurfaceOpener).toHaveBeenCalledWith(opener);
    await session.reserveAppGraphicsSurface!(7);
    expect(reserveAppGraphicsSurface).toHaveBeenCalledWith(7);
    expect(attachGraphicsSurface).not.toHaveBeenCalled();
    await session.attachGraphicsSurface!(7);
    expect(attachGraphicsSurface).toHaveBeenCalledTimes(1);
    expect(attachGraphicsSurface).toHaveBeenCalledWith(7);
    const firstPointer = await session.captureAppGraphicsPointer!(7);
    await session.retireAppGraphicsSurface!(7, 32);
    expect(retireAppGraphicsSurface).toHaveBeenCalledWith(7, 32);
    await expect(session.retireAppGraphicsSurface!(7, 0)).rejects.toThrow("attachment epoch");
    expect(retireAppGraphicsSurface).toHaveBeenCalledTimes(1);
    expect(detachGraphicsSurface).not.toHaveBeenCalled();
    await session.detachGraphicsSurface!();
    expect(detachGraphicsSurface).toHaveBeenCalledTimes(1);
    const retired = new Error("selected surface retired");
    await session.attachGraphicsSurface!(7);
    const replacementPointer = await session.captureAppGraphicsPointer!(7);
    const event = { kind: "mouseUp", x: 12, y: 25, button: 0 } as const;
    const key = { kind: "menuMnemonic", key: "é" } as const;
    const openFocused = { kind: "menuContext" } as const;
    handleAppGraphicsPointer.mockRejectedValueOnce(retired).mockResolvedValueOnce(true).mockResolvedValueOnce(true);
    await expect(firstPointer(openFocused)).rejects.toBe(retired);
    await expect(replacementPointer(event)).resolves.toBe(true);
    await expect(replacementPointer(key)).resolves.toBe(true);
    await expect(replacementPointer(openFocused)).resolves.toBe(false);
    expect(handleAppGraphicsPointer.mock.calls).toEqual([[7, 31, openFocused], [7, 32, event], [7, 32, key], [7, 32, openFocused]]);
    const optedIn: ExecuteRequest = {
      source: { kind: "text", name: "<test>", text: "1" },
      allowActiveAppGraphicsInput: true,
    };
    await session.executeRequest(optedIn);
    expect(executeRequest).toHaveBeenCalledWith(optedIn);
    const earlierRun = await session.captureActiveAppGraphicsPointer!(7);
    const currentRun = await session.captureActiveAppGraphicsPointer!(7);
    handleActiveAppGraphicsPointer.mockRejectedValueOnce(retired).mockResolvedValueOnce(true);
    await expect(earlierRun(event)).rejects.toBe(retired);
    await expect(currentRun(openFocused)).resolves.toBe(true);
    expect(handleActiveAppGraphicsPointer.mock.calls).toEqual([[7, 17, 32, event], [7, 18, 32, openFocused]]);
    expect(handleAppGraphicsPointer).toHaveBeenCalledTimes(4);

    captureAppGraphicsPointerEpoch.mockReturnValueOnce(81);
    captureActiveAppGraphicsPointerSelection.mockReturnValueOnce({ runGeneration: 19, surfaceEpoch: 32 });
    const idleEditor = await session.captureAppGraphicsEditor!(7);
    const activeEditor = await session.captureActiveAppGraphicsEditor!(7);
    expect(activeEditor).toMatchObject({ runGeneration: 19, surfaceEpoch: 32 });
    await expect(idleEditor.begin(12, 25)).resolves.toEqual(focus);
    await expect(activeEditor.begin(12, 25)).resolves.toEqual(focus);
    expect(beginAppGraphicsEditor.mock.calls).toEqual([[7, 81, 12, 25]]);
    expect(beginActiveAppGraphicsEditor.mock.calls).toEqual([[7, 19, 32, 12, 25]]);
    const contacts = { press: [12, 25], release: [13, 25] } as const;
    let hidePopup!: (state: "hidden" | "retired") => void;
    const nativeClose = new Promise<"hidden" | "retired">((resolve) => { hidePopup = resolve; });
    openActiveAppEditorContext.mockResolvedValueOnce({ closed: nativeClose });
    const popup = await activeEditor.openContext!(focus.generation, contacts);
    expect(openActiveAppEditorContext.mock.calls).toEqual([[7, 19, 32, 9, contacts]]);
    expect(popup).not.toBeNull();
    hidePopup("hidden");
    await expect(popup!.closed).resolves.toBe("hidden");
    await expect(activeEditor.openContext!(focus.generation, {
      ...contacts, release: [Number.NaN, 25],
    })).rejects.toThrow("two exact canvas contacts");
    expect(openActiveAppEditorContext).toHaveBeenCalledTimes(1);
    const keyboard = { kind: "keyboard" } as const;
    openActiveAppEditorContext.mockResolvedValueOnce({ closed: Promise.resolve("retired") });
    const fromKey = await activeEditor.openContext!(focus.generation, keyboard);
    expect(openActiveAppEditorContext.mock.calls[1]).toEqual([7, 19, 32, 9, keyboard]);
    await expect(fromKey!.closed).resolves.toBe("retired");
    beginActiveAppGraphicsEditor.mockReturnValueOnce(null);
    await expect(activeEditor.begin(0, 0)).resolves.toBeNull();
    const draft = { kind: "draft", text: "edited" } as const;
    const commit = { kind: "commit", reason: "blur", text: "edited" } as const;
    await expect(activeEditor.input(focus.generation, draft)).resolves.toBe("draftObserved");
    await expect(idleEditor.input(focus.generation, commit)).resolves.toBe("committed");
    expect(handleActiveAppGraphicsEditor.mock.calls).toEqual([[7, 19, 32, 9, draft]]);
    expect(handleAppGraphicsEditor.mock.calls).toEqual([[7, 81, 9, commit]]);

    await expect(activeEditor.begin(1e100, 0)).rejects.toThrow("finite canvas coordinates");
    expect(beginActiveAppGraphicsEditor).toHaveBeenCalledTimes(2);
    beginActiveAppGraphicsEditor.mockReturnValueOnce({ ...focus, bounds: [20, 2, 1, 30] });
    await expect(activeEditor.begin(12, 25)).rejects.toThrow("invalid focus");
    captureActiveAppGraphicsPointerSelection.mockReturnValueOnce({ runGeneration: 2 ** 32, surfaceEpoch: 32 });
    await expect(session.captureActiveAppGraphicsEditor!(7)).rejects.toThrow("did not return valid generation identities");
    await expect(activeEditor.input(0, draft)).rejects.toThrow("valid focus generation");
    for (const invalidText of ["multi\nline", "\ud800", "🚀".repeat(1025)]) {
      await expect(activeEditor.input(9, { kind: "draft", text: invalidText })).rejects.toThrow("single-line text");
    }
    expect(handleActiveAppGraphicsEditor).toHaveBeenCalledTimes(1);
    handleActiveAppGraphicsEditor.mockResolvedValueOnce("committed");
    await expect(activeEditor.input(9, draft)).rejects.toThrow("invalid receipt");
    handleActiveAppGraphicsEditor.mockRejectedValueOnce(retired);
    await expect(activeEditor.input(9, commit)).rejects.toBe(retired);
    expect(handleActiveAppGraphicsEditor).toHaveBeenCalledTimes(3);
    expect(handleAppGraphicsEditor).toHaveBeenCalledTimes(1);

    attachGraphicsSurface.mockImplementation(() => { throw retired; });
    await expect(session.attachGraphicsSurface!(7)).rejects.toBe(retired);
    native.attachGraphicsSurface = undefined;
    await expect(session.attachGraphicsSurface!(7)).rejects.toThrow("attachGraphicsSurface");
    native.detachGraphicsSurface = undefined;
    await expect(session.detachGraphicsSurface!()).rejects.toThrow("detachGraphicsSurface");
    let releaseCommit!: (receipt: unknown) => void;
    handleActiveAppGraphicsEditor.mockImplementationOnce(() => new Promise(resolve => { releaseCommit = resolve; }));
    const pendingCommit = activeEditor.input(9, commit);
    session.dispose();
    releaseCommit("committed");
    await expect(pendingCommit).rejects.toThrow("disposed");
    await expect(activeEditor.begin(12, 25)).rejects.toThrow("disposed");
    await expect(idleEditor.input(9, commit)).rejects.toThrow("disposed");
    await expect(currentRun(event)).rejects.toThrow("disposed");
    await expect(replacementPointer(event)).rejects.toThrow("disposed");
    await expect(session.attachGraphicsSurface!(7)).rejects.toThrow("disposed");
    await expect(session.detachGraphicsSurface!()).rejects.toThrow("disposed");
    await expect(session.setStagedAppEditorSurfaceOpener!(opener)).rejects.toThrow("disposed");
  });

  it("refuses active app input when the loaded Wasm lacks the matched bridge", async () => {
    const executeRequest = vi.fn();
    const native = createMockNativeSession({
      executeRequest,
      setStagedAppEditorSurfaceOpener: vi.fn(),
      captureActiveAppGraphicsPointerSelection: vi.fn(),
      beginActiveAppGraphicsEditor: vi.fn(),
      captureAppGraphicsPointerEpoch: vi.fn(),
      handleAppGraphicsEditor: vi.fn(),
    });
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => native,
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    expect(session.captureActiveAppGraphicsPointer).toBeUndefined();
    expect(session.captureActiveAppGraphicsEditor).toBeUndefined();
    expect(session.captureAppGraphicsEditor).toBeUndefined();
    expect(session.setStagedAppEditorSurfaceOpener).toBeUndefined();
    await expect(session.executeRequest({
      source: { kind: "text", name: "<test>", text: "1" }, allowActiveAppGraphicsInput: true,
    })).rejects.toThrow("selected app input during execution");
    expect(executeRequest).not.toHaveBeenCalled();
  });

  it("forwards selected host presenters without replacing the request abort signal", async () => {
    const setInputDialogHandler = vi.fn();
    const setListDialogHandler = vi.fn();
    const setQuestionDialogHandler = vi.fn();
    const setClipboardHandler = vi.fn();
    const setExternalWebHandler = vi.fn<(handler: ExternalWebHandler | null) => void>();
    const native = createMockNativeSession({
      setListDialogHandler, setInputDialogHandler, setQuestionDialogHandler, setClipboardHandler, setExternalWebHandler
    });
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => native,
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    const controller = new AbortController();
    const input: InputDialogHandler = (request, signal) => {
      expect(signal).toBe(controller.signal);
      expect(request.fields[0]).toEqual({ prompt: "Name", rows: 2, columns: 12, default_value: "before" });
      return { kind: "submitted", values: ["after"] };
    };
    const question: QuestionDialogHandler = () => ({ kind: "dismissed" });
    await session.setInputDialogHandler!(input);
    await session.setQuestionDialogHandler!(question);
    expect(setInputDialogHandler).toHaveBeenCalledWith(input);
    expect(setQuestionDialogHandler).toHaveBeenCalledWith(question);
    const installed = setInputDialogHandler.mock.calls[0][0] as InputDialogHandler;
    expect(await installed({ title: "Inputs", fields: [{ prompt: "Name", rows: 2, columns: 12, default_value: "before" }],
      defaults_provided: true, resize: false, window_style: "modal", interpreter: "plain" }, controller.signal))
      .toEqual({ kind: "submitted", values: ["after"] });
    expect(controller.signal.aborted).toBe(false);
    const clipboard: ClipboardHandler = (request, signal) => {
      expect(signal).toBe(controller.signal);
      return request.kind === "read_text" ? { kind: "text", text: "fake clipboard" } : { kind: "written" };
    };
    await session.setClipboardHandler!(clipboard);
    expect(setClipboardHandler).toHaveBeenCalledWith(clipboard);
    const installedClipboard = setClipboardHandler.mock.calls[0][0] as ClipboardHandler;
    expect(await installedClipboard({ kind: "read_text" }, controller.signal)).toEqual({ kind: "text", text: "fake clipboard" });
    await session.setClipboardHandler!(null);
    expect(setClipboardHandler).toHaveBeenLastCalledWith(null);
    native.setClipboardHandler = undefined;
    await expect(session.setClipboardHandler!(clipboard)).rejects.toThrow("does not expose setClipboardHandler");
    const select: ListDialogHandler = (request, signal) => {
      expect(signal).toBe(controller.signal);
      expect(request.initial).toEqual([1]);
      return { kind: "selected", indices: [0, 2] };
    };
    await session.setListDialogHandler!(select);
    const presenter = setListDialogHandler.mock.calls[0][0] as ListDialogHandler;
    expect(await presenter({
      title: "Colors", prompt: ["Pick colors"], items: ["Red", "Blue", "Green"],
      multiple: true, initial: [1], list_size: [160, 300], ok_label: "OK", cancel_label: "Cancel"
    }, controller.signal)).toEqual({ kind: "selected", indices: [0, 2] });
    await session.setListDialogHandler!(null);
    expect(setListDialogHandler).toHaveBeenLastCalledWith(null);
    native.setListDialogHandler = undefined;
    await expect(session.setListDialogHandler!(select)).rejects.toThrow("does not expose setListDialogHandler");
    await session.setInputDialogHandler!(null);
    expect(setInputDialogHandler).toHaveBeenLastCalledWith(null);
    expect(setQuestionDialogHandler).toHaveBeenCalledTimes(1);
    native.setInputDialogHandler = undefined;
    await expect(session.setInputDialogHandler!(input)).rejects.toThrow("does not expose setInputDialogHandler");
    const launch: ExternalWebHandler = async (address, signal) => {
      expect(address).toBe("https://example.test/a%20b");
      expect(signal).toBe(controller.signal);
      return "launch_failed";
    };
    await session.setExternalWebHandler!(launch);
    expect(setExternalWebHandler).toHaveBeenCalledWith(launch);
    const installedLaunch = setExternalWebHandler.mock.calls[0]?.[0];
    if (!installedLaunch) throw new Error("expected the installed external browser handler");
    expect(await installedLaunch("https://example.test/a%20b", controller.signal)).toBe("launch_failed");
    await session.setExternalWebHandler!(null);
    expect(setExternalWebHandler).toHaveBeenLastCalledWith(null);
    native.setExternalWebHandler = undefined;
    await expect(session.setExternalWebHandler!(launch)).rejects.toThrow("does not expose setExternalWebHandler");
    session.dispose();
    await expect(session.setListDialogHandler!(select)).rejects.toThrow("disposed");
    await expect(session.setInputDialogHandler!(input)).rejects.toThrow("disposed");
    await expect(session.setClipboardHandler!(clipboard)).rejects.toThrow("disposed");
    await expect(session.setExternalWebHandler!(launch)).rejects.toThrow("disposed");
  });

  it("forwards the Property Inspector handler and its edits", async () => {
    const setPropertyInspectorHandler = vi.fn();
    const rows = [{ name: "Name", value: "Both", editable: true }];
    const applyPropertyInspectorEdit = vi.fn(async () => rows);
    const native = createMockNativeSession({ setPropertyInspectorHandler, applyPropertyInspectorEdit });
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => native,
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    const handler: import("./index.js").PropertyInspectorHandler = request =>
      ({ kind: request.kind === "close" ? "closed" : "shown" });
    await session.setPropertyInspectorHandler!(handler);
    expect(setPropertyInspectorHandler).toHaveBeenCalledWith(handler);
    await expect(session.applyPropertyInspectorEdit!("Name", "Both")).resolves.toEqual(rows);
    expect(applyPropertyInspectorEdit).toHaveBeenCalledWith("Name", "Both");
    native.applyPropertyInspectorEdit = undefined;
    await expect(session.applyPropertyInspectorEdit!("Name", "x")).rejects.toThrow("does not expose applyPropertyInspectorEdit");
    session.dispose();
    await expect(session.setPropertyInspectorHandler!(null)).rejects.toThrow("disposed");
  });

  it("rejects absent, stale, or future string-wire schemas before creating a session", async () => {
    for (const version of [undefined, 0, 2]) {
      const initialize = vi.fn();
      __internals.setNativeModuleOverride({
        default: async () => {},
        initRunMat: initialize,
        ...(version === undefined ? {} : { stringElementWireSchemaVersion: () => version }),
      } as NativeModule);
      await expect(initRunMat({ enableGpu: false })).rejects.toThrow("Incompatible RunMat string wire schema");
      expect(initialize).not.toHaveBeenCalled();
    }
  });

  it("returns plain geometry preview objects from flattened WASM maps", async () => {
    const payload = new Map<string, unknown>([
      ["geometrySceneHandle", 17], ["sceneKind", "mesh"],
      ["geometrySummary", new Map([["units", "meter"]])],
      ["regions", [new Map([["id", "face_000008"]])]],
    ]);
    const previewGeometry = vi.fn(async () => payload);
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({ previewGeometry: previewGeometry as NativeSession["previewGeometry"] }),
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    await expect(session.previewGeometry("bracket.stp")).resolves.toEqual({
      geometrySceneHandle: 17, sceneKind: "mesh", geometrySummary: { units: "meter" },
      regions: [{ id: "face_000008" }],
    });
    expect(previewGeometry).toHaveBeenCalledWith("bracket.stp", null);
    await session.dispose();
  });

  it("previews a study's geometry through the typed WASM API as a plain object", async () => {
    const payload = new Map<string, unknown>([
      ["geometrySceneHandle", 21], ["sceneKind", "mesh"], ["format", "brep"],
      ["regions", [new Map([["id", "mount"]])]],
    ]);
    const previewFeaStudyGeometry = vi.fn(async () => payload);
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({ previewFeaStudyGeometry: previewFeaStudyGeometry as NativeSession["previewFeaStudyGeometry"] }),
    } as NativeModule);
    const session = await initRunMat({ enableGpu: false });
    const revision = new Array<number>(32).fill(7) as FeaSourceCheckResult["revision"];
    await expect(session.previewFeaStudyGeometry("/simulation/skid.fea", "skid_static", { maxTriangles: 1000 }, revision)).resolves.toEqual({
      geometrySceneHandle: 21, sceneKind: "mesh", format: "brep", regions: [{ id: "mount" }],
    });
    expect(previewFeaStudyGeometry).toHaveBeenCalledWith("/simulation/skid.fea", "skid_static", { maxTriangles: 1000 }, revision);
    await session.previewFeaStudyGeometry("/simulation/skid.fea", "skid_static");
    expect(previewFeaStudyGeometry).toHaveBeenLastCalledWith("/simulation/skid.fea", "skid_static", null, null);
    await session.dispose();
  });

  it("delegates FEA source checks to the typed WASM API", async () => {
    const checkResult: FeaSourceCheckResult = {
      contract: "assessments_v1",
      revision: Array(32).fill(0), status: "valid", rootModule: "models/bracket.fea",
      program: { studies: [], sweeps: [], executionPolicies: [], executionBindings: [], materials: [], geometries: [], meshes: [], models: [] },
      sourceIndex: { entries: [] }, diagnostics: [],
    };
    const checkFeaSource = vi.fn(async () => checkResult);
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({ checkFeaSource }),
    } as NativeModule);

    const session = await initRunMat({ enableGpu: false });

    await expect(session.checkFeaSource("models/bracket.fea")).resolves.toEqual(checkResult);
    expect(checkFeaSource).toHaveBeenCalledWith("models/bracket.fea");
    const inputManifest = { snapshotId: "captured", entries: [] };
    await expect(session.checkFeaSource("models/bracket.fea", inputManifest)).resolves.toEqual(checkResult);
    expect(checkFeaSource).toHaveBeenLastCalledWith("models/bracket.fea", inputManifest);
    const study: FeaSourceCheckResult["program"]["studies"][number] = {
      module_path: "models/bracket.fea", study_id: "response",
      geometry: { definition: { module_path: "models/bracket.fea", geometry_id: "part" }, arguments: [] },
      mesh: { module_path: "models/bracket.fea", mesh_id: "part" },
      model: { model: { module_path: "models/bracket.fea", model_id: "structure" }, arguments: [] },
      inputs: [], outputs: [], assessments: [],
      sequence: { sequence_id: "response", steps: [], dependencies: [], transitions: [], branches: [] },
    };
    const current = { ...checkResult, program: { ...checkResult.program, studies: [study] } };
    checkFeaSource.mockResolvedValueOnce(current);
    await expect(session.checkFeaSource("models/bracket.fea")).resolves.toEqual(current);
    // Empty inventories may be omitted by canonical serde without weakening admission.
    const stale = { ...study };
    Reflect.deleteProperty(stale, "assessments");
    checkFeaSource.mockResolvedValueOnce({ ...current, program: { ...current.program, studies: [stale] } });
    await expect(session.checkFeaSource("models/bracket.fea")).resolves.toMatchObject({ contract: "assessments_v1" });
    // An older binary lacks the contract marker even when its program shape looks valid.
    const incompatible = { ...current };
    Reflect.deleteProperty(incompatible, "contract");
    checkFeaSource.mockResolvedValueOnce(incompatible);
    await expect(session.checkFeaSource("models/bracket.fea")).rejects.toThrow("incompatible study format");
  });

  it("keeps selected FEA publication on its own Wasm methods and preserves the exact key", async () => {
    const planId = "bfd402f7-84da-46be-b030-3aa480f3e5d0";
    const inputManifest: RunInputSelection = { snapshotId: "captured", entries: [] };
    const revision = Array.from({ length: 32 }, () => 1);
    const id = Array.from({ length: 16 }, () => 2);
    const key = streamedWorkspaceSchemas.sealedCommitKey.parse({
      authority: Array.from({ length: 32 }, () => 3),
      logical: { root: "/artifacts", excluded_subtrees: [] },
      start: { id, selection: { root: "/project/artifacts", excluded_subtrees: [] }, expected_revision: revision },
      finish: { id, edit_count: 1, fingerprint: Array.from({ length: 32 }, () => 4) },
    });
    const lostReply = new Error("Finish reply was lost");
    const record = vi.fn<FeaPublicationRecorder>(async () => true);
    const runFeaSource = vi.fn(async () => { throw new Error("ordinary run was called"); });
    const runFeaSourceWithRetainedReceipt = vi.fn(async (
      _path: string, originalPlan: string, _selection: typeof inputManifest | undefined, recorder: FeaPublicationRecorder,
    ) => {
      expect(await recorder(originalPlan, key)).toBe(true);
      throw lostReply;
    });
    const published = { type: "published" as const, receipt: { id, revision } };
    const recoverFeaWorkspacePublication = vi.fn(async () => published);
    const setModule = (retained: boolean) => __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => ({
        ...createMockNativeSession(), runFeaSource,
        ...(retained ? { runFeaSourceWithRetainedReceipt, recoverFeaWorkspacePublication } : {}),
      }),
    } as NativeModule);

    setModule(false);
    const old = await initRunMat({ enableGpu: false });
    await expect(old.runFeaSourceWithRetainedReceipt!("model.fea", planId, inputManifest, record)).rejects.toThrow(/Reload/);
    await expect(old.recoverFeaWorkspacePublication!(key)).rejects.toThrow(/Reload/);
    await old.dispose();
    expect(record).not.toHaveBeenCalled();

    setModule(true);
    const current = await initRunMat({ enableGpu: false });
    await expect(current.runFeaSourceWithRetainedReceipt!("model.fea", planId, inputManifest, record)).rejects.toBe(lostReply);
    expect(runFeaSourceWithRetainedReceipt).toHaveBeenCalledWith("model.fea", planId, inputManifest, record);
    expect(record).toHaveBeenCalledWith(planId, key);
    await expect(current.recoverFeaWorkspacePublication!(key)).resolves.toBe(published);
    expect(recoverFeaWorkspacePublication).toHaveBeenCalledWith(key);
    expect(runFeaSource).not.toHaveBeenCalled();
    await current.dispose();
  });

  it("forwards dynamic language policy and error namespace updates", async () => {
    const setLanguageCompat = vi.fn();
    const setErrorNamespace = vi.fn();
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({
        setLanguageCompat,
        setErrorNamespace,
      }),
    } as NativeModule);

    const session = await initRunMat({ enableGpu: false });
    session.setLanguageCompat("runmat");
    session.setErrorNamespace("Acme");

    expect(setLanguageCompat).toHaveBeenCalledWith("runmat");
    expect(setErrorNamespace).toHaveBeenCalledWith("Acme");
  });

  it("passes provided fs provider into native init options", async () => {
    const options: any[] = [];
    const fsProvider = createFsProviderStub();
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        options.push(opts);
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await initRunMat({ fsProvider, enableGpu: false });

    expect(options[0].fsProvider).toBe(fsProvider);
  });

  it("passes explicit settings and telemetry policy through to native init", async () => {
    const captured: any[] = [];
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return createMockNativeSession();
      },
      resolveRuntimeSettings: vi.fn(() => ({
        config: { accelerate: { enabled: false, provider: "wgpu", allow_inprocess_fallback: true } },
        sources: { "runtime.accelerate.enabled": { layer: "user", path: null } }
      }))
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await initRunMat({ applicationSettings: "isolatedMemory", telemetryConsent: false, enableGpu: false });

    expect(captured).toHaveLength(1);
    expect(captured[0].telemetryConsent).toBe(false);
    expect(captured[0].applicationSettings).toBe("isolatedMemory");
    await initRunMat({ enableGpu: false });
    expect(captured[1].applicationSettings).toBeUndefined();
    const runtimeSettings = { userSettingsJson: '{"runtime":{"accelerate":{"enabled":false}}}' };
    await initRunMat({ runtimeSettings });
    expect(captured[2].runtimeSettings).toBe(runtimeSettings);
    expect(captured[2].enableGpu).toBe(false);
    for (const field of ["enableJit", "verbose", "telemetryConsent", "wgpuPowerPreference", "wgpuForceFallbackAdapter"]) {
      expect(captured[2][field]).toBeUndefined();
    }
    expect(native.resolveRuntimeSettings).toHaveBeenCalledWith(runtimeSettings);
  });

  it("passes the browser execution host through without interpreting it", async () => {
    const captured: any[] = [];
    const executionHost = {
      capabilities: { topology: "serial" as const, maxWorkers: 1 },
      launch: vi.fn(async () => ({ outcome: "success" })),
      cancel: vi.fn()
    };
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (options: any) => {
        captured.push(options);
        return createMockNativeSession();
      }
    } as NativeModule);

    await initRunMat({ executionHost, enableGpu: false });

    expect(captured[0].executionHost).toBe(executionHost);
  });

  it("delegates exact program execution to the portable wasm export", async () => {
    const execute = vi.fn(async (request) => ({
      outcome: "success",
      request
    }));
    __internals.setNativeModuleOverride({
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession(),
      executeProgramArtifact: execute
    } as NativeModule);

    await expect(executeProgramArtifact({ schemaVersion: 1 })).resolves.toEqual({
      outcome: "success",
      request: { schemaVersion: 1 }
    });
  });

  it("passes telemetry id and exposes telemetryClientId()", async () => {
    const captured: any[] = [];
    const nativeSession = createMockNativeSession({
      telemetryClientId: () => "cid-native"
    });
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return nativeSession;
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({
      telemetryId: "cid-host",
      enableGpu: false
    });

    expect(captured).toHaveLength(1);
    expect(captured[0].telemetryId).toBe("cid-host");
    expect(session.telemetryClientId()).toBe("cid-native");
  });

  it("passes scatter/surface overrides to native init", async () => {
    const captured: any[] = [];
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await initRunMat({
      scatterTargetPoints: 250_000,
      surfaceVertexBudget: 1_000_000,
      enableGpu: false
    });

    expect(captured).toHaveLength(1);
    expect(captured[0].scatterTargetPoints).toBe(250_000);
    expect(captured[0].surfaceVertexBudget).toBe(1_000_000);
  });

  it("passes log level preference to native init", async () => {
    const captured: any[] = [];
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => { },
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await initRunMat({
      logLevel: "trace",
      enableGpu: false
    });

    expect(captured).toHaveLength(1);
    expect(captured[0].logLevel).toBe("trace");
  });

  it("disables GPU when navigator.gpu is unavailable", async () => {
    const captured: any[] = [];
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const originalNavigator = (globalThis as any).navigator;
    Object.defineProperty(globalThis, "navigator", {
      value: {},
      configurable: true
    });
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    await initRunMat({ enableGpu: true });

    expect(captured).toHaveLength(1);
    expect(captured[0].enableGpu).toBe(false);
    expect(warnSpy).toHaveBeenCalled();

    warnSpy.mockRestore();
    Object.defineProperty(globalThis, "navigator", {
      value: originalNavigator,
      configurable: true
    });
  });

  it("auto-registers the default filesystem provider when none is supplied", async () => {
    const autoProvider = createFsProviderStub();
    const defaultSpy = vi
      .spyOn(defaultFs, "createDefaultFsProvider")
      .mockResolvedValue(autoProvider);
    const captured: any[] = [];
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async (opts: any) => {
        captured.push(opts);
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await initRunMat({ enableGpu: false });

    expect(defaultSpy).toHaveBeenCalledOnce();
    expect(captured).toHaveLength(1);
    expect(captured[0].fsProvider).toBe(autoProvider);
  });

  it("initializes collector policy before creating a plot surface", async () => {
    const order: string[] = [];
    const createSurfaceSpy = vi.fn(async () => {
      order.push("createPlotSurface");
    });
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      createPlotSurface: createSurfaceSpy,
      initRunMat: async () => {
        order.push("initRunMat");
        return createMockNativeSession();
      }
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const canvas = { id: "canvas" } as unknown as HTMLCanvasElement;
    await initRunMat({ plotCanvas: canvas, enableGpu: false });

    // Renderer initialization can install process logging, so effective collector policy must win first.
    expect(order).toEqual(["initRunMat", "createPlotSurface"]);
    expect(createSurfaceSpy).toHaveBeenCalledWith(canvas);
  });

  it("surfaces structured errors from createPlotSurface", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      createPlotSurface: async () => {
        const err = new Error("canvas failed") as Error & { code?: string };
        err.code = "PlotCanvas";
        throw err;
      },
      initRunMat: async () => createMockNativeSession()
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(
      initRunMat({ plotCanvas: {} as HTMLCanvasElement, enableGpu: false })
    ).rejects.toMatchObject({ code: "PlotCanvas" });
  });

  it("routes real viewer configuration, supported AA and classified trackpad events", async () => {
    const configure = vi.fn();
    const event = vi.fn();
    __internals.setNativeModuleOverride({ stringElementWireSchemaVersion: () => 1, default: async () => {},
      configurePlotSurfaceViewer: configure, plotSurfaceAntialiasingModes: () => ["off", "x4"], handlePlotSurfaceEvent: event } as NativeModule);
    const navigation = { preset: "cad" as const, orbitCenter: "underCursor" as const, zoomSpeed: 2, reverseZoom: true, trackpadPan: true };
    await configurePlotSurfaceViewer(7, navigation, "x4");
    expect(configure).toHaveBeenCalledWith(7, navigation, "x4");
    expect(await plotSurfaceAntialiasingModes(7)).toEqual(["off", "x4"]);
    const scroll = { kind: "trackpadScroll" as const, x: 30, y: 40, wheelDeltaX: 2, wheelDeltaY: 3, wheelDeltaMode: 0 };
    await handlePlotSurfaceEvent(7, scroll);
    expect(event).toHaveBeenCalledWith(7, scroll);
  });

  it("disposes the session and blocks further calls", async () => {
    const disposeSpy = vi.fn();
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          dispose: disposeSpy
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    session.dispose();
    expect(disposeSpy).toHaveBeenCalledOnce();
    expect(() => session.telemetryConsent()).toThrow(/disposed/);
    // dispose is idempotent
    session.dispose();
    expect(disposeSpy).toHaveBeenCalledTimes(1);
  });

  it("exposes memory usage stats from the native session", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          memoryUsage: () => ({ bytes: 1024, pages: 16 })
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    await expect(session.memoryUsage()).resolves.toEqual({ bytes: 1024, pages: 16 });
  });
});

describe("renderFigureImage", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("returns bytes from the native binding", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      renderFigureImage: vi.fn(async (handle: number | null, width: number, height: number) => {
        expect(handle).toBeNull();
        expect(width).toBe(0);
        expect(height).toBe(0);
        return new Uint8Array([1, 2, 3]);
      })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const bytes = await renderFigureImage();
    expect(Array.from(bytes)).toEqual([1, 2, 3]);
    expect(native.renderFigureImage).toHaveBeenCalledWith(null, 0, 0);
  });

  it("forwards options and surfaces figure errors", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      renderFigureImage: vi.fn(async () => {
        throw { code: "InvalidHandle", handle: 77 };
      })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(renderFigureImage({ handle: 77, width: 640, height: 480 })).rejects.toMatchObject({
      code: "InvalidHandle",
      handle: 77
    });
    expect(native.renderFigureImage).toHaveBeenCalledWith(77, 640, 480);
  });

  it("throws when cameraState is requested but unsupported", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      renderFigureImage: vi.fn(async () => new Uint8Array([1]))
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(
      renderFigureImage({ cameraState: { projection: "2d", xMin: 0, xMax: 1, yMin: 0, yMax: 1 } })
    ).rejects.toThrow(/renderFigureImageWithCameraState/);
    expect(native.renderFigureImage).not.toHaveBeenCalled();
  });

  it("only uses textmark export when a textmark was explicitly requested", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      renderFigureImage: vi.fn(async () => new Uint8Array([1, 2, 3])),
      renderFigureImageWithTextmark: vi.fn(async () => new Uint8Array([9, 9, 9]))
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const plain = await renderFigureImage();
    expect(Array.from(plain)).toEqual([1, 2, 3]);
    expect(native.renderFigureImage).toHaveBeenCalledWith(null, 0, 0);
    expect(native.renderFigureImageWithTextmark).not.toHaveBeenCalled();

    const marked = await renderFigureImage({ textmark: "draft" });
    expect(Array.from(marked)).toEqual([9, 9, 9]);
    expect(native.renderFigureImageWithTextmark).toHaveBeenCalledWith(null, 0, 0, "draft");
  });
});

describe("figure scene bindings", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("exports figure scenes from async native bindings as Uint8Array", async () => {
    const spy = vi.fn(async () => new Uint8Array([7, 8, 9]));
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      exportFigureScene: spy
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const scene = await exportFigureScene(11);
    expect(Array.from(scene ?? [])).toEqual([7, 8, 9]);
    expect(spy).toHaveBeenCalledWith(11);
  });

  it("imports figure scenes and returns created handle", async () => {
    const scene = new Uint8Array([1, 2, 3]);
    const spy = vi.fn(() => 42);
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      importFigureScene: spy
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(importFigureScene(scene)).resolves.toBe(42);
    expect(spy).toHaveBeenCalledWith(scene);
  });

  it("imports figure scenes by artifact path", async () => {
    const spy = vi.fn(() => 77);
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      importFigureSceneFromPath: spy,
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(importFigureSceneFromPath("./.artifacts/objects/aa/scene.scene.json")).resolves.toBe(77);
    expect(spy).toHaveBeenCalledWith("./.artifacts/objects/aa/scene.scene.json");
  });

  it("rejects with a coerced figure error when figure scene import throws", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      importFigureScene: vi.fn(() => {
        throw { code: "ReplayDecodeFailed" };
      })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(importFigureScene(new Uint8Array([9, 9, 9]))).rejects.toMatchObject({
      code: "ReplayDecodeFailed"
    });
  });

  it("returns null when figure scene bindings are unavailable", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {}
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(exportFigureScene(3)).resolves.toBeNull();
    await expect(importFigureScene(new Uint8Array([1]))).resolves.toBeNull();
  });
});

describe("workspace replay bindings", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("forwards workspace export mode to native module", async () => {
    const spy = vi.fn(async () => new Uint8Array([4, 5, 6]));
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      exportWorkspaceState: spy
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const bytes = await exportWorkspaceState({ includeVariables: "force" });
    expect(Array.from(bytes ?? [])).toEqual([4, 5, 6]);
    expect(spy).toHaveBeenCalledWith("force");
  });

  it("imports workspace state and reports failures", async () => {
    const state = new Uint8Array([9]);
    const okNative: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      importWorkspaceState: vi.fn(() => true)
    } as NativeModule;
    __internals.setNativeModuleOverride(okNative);

    await expect(importWorkspaceState(state)).resolves.toBe(true);

    const failingNative: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      importWorkspaceState: vi.fn(() => {
        throw new Error("bad state");
      })
    } as NativeModule;
    __internals.setNativeModuleOverride(failingNative);

    await expect(importWorkspaceState(state)).resolves.toBe(false);
  });

  it("wires session workspace export/import helpers", async () => {
    const exportSpy = vi.fn(async () => new Uint8Array([2, 2]));
    const importSpy = vi.fn(() => true);
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          exportWorkspaceState: exportSpy,
          importWorkspaceState: importSpy
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    const exported = await session.exportWorkspaceState({ includeVariables: "off" });
    const imported = await session.importWorkspaceState(new Uint8Array([3, 3]));

    expect(Array.from(exported ?? [])).toEqual([2, 2]);
    expect(imported).toBe(true);
    expect(exportSpy).toHaveBeenCalledWith("off");
    expect(importSpy).toHaveBeenCalledWith(new Uint8Array([3, 3]));
  });
});

describe("normalizeResumeInputValue", () => {
  it("coerces scalar inputs into line payloads", () => {
    expect(__internals.normalizeResumeInputValue("abc")).toEqual({
      kind: "line",
      value: "abc"
    });
    expect(__internals.normalizeResumeInputValue(42)).toEqual({
      kind: "line",
      value: "42"
    });
    expect(__internals.normalizeResumeInputValue(null)).toEqual({
      kind: "line",
      value: ""
    });
  });

  it("honors keyPress payloads", () => {
    expect(
      __internals.normalizeResumeInputValue({ kind: "keyPress" })
    ).toEqual({ kind: "keyPress" });
  });

  it("propagates error payloads", () => {
    expect(
      __internals.normalizeResumeInputValue({ error: "cancelled" })
    ).toEqual({ error: "cancelled" });
  });
});

describe("ExecuteResult passthroughs", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("preserves clear-screen stdout control entries from the native session", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          executeRequest: () => ({
            ...baseExecuteResult,
            stdout: [{ stream: "clear", text: "", timestampMs: 123 }]
          })
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    const result = await session.executeRequest({
      source: { kind: "text", name: "<test>", text: "clc;" }
    });
    expect(result.stdout).toEqual([{ stream: "clear", text: "", timestampMs: 123 }]);
  });

  it("retains structured companion source identity on compile errors", async () => {
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          executeRequest: () => {
            throw {
              kind: "compile",
              message: "companion compile failure",
              diagnostic: "companion.m:2:1: companion compile failure",
              span: { start: 7, end: 10, line: 2, column: 1 },
              sourceId: 1,
              sourceName: "companion.m",
              sourcePath: "companion.m"
            };
          }
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);
    const session = await initRunMat({ enableGpu: false });
    let caught: unknown;
    try {
      await session.executeRequest({
        source: { kind: "text", name: "primary.m", text: "x = 1;" }
      });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(RunMatExecutionError);
    expect(caught).toMatchObject({
      sourceId: 1,
      sourceName: "companion.m",
      sourcePath: "companion.m",
      span: { start: 7, end: 10, line: 2, column: 1 }
    });
  });
});

describe("workspace hover provider", () => {
  it("formats workspace metadata in hover tooltips", async () => {
    const harness = createHoverHarness();
    harness.controller.updateWorkspace({
      full: true,
      version: 1,
      values: [
        {
          name: "A",
          className: "double",
          dtype: "double",
          shape: [2, 2],
          isGpu: false,
          sizeBytes: 64,
          preview: { values: [1, 2, 3], truncated: false },
          residency: "cpu"
        }
      ]
    });
    const hover = await harness.provider.provideHover(harness.model, harness.position);
    expect(hover?.contents[0].value).toContain("Class: `double`");
    expect(hover?.contents[0].value).toContain("Shape: 2×2");
  });

  it("materializes truncated previews only once", async () => {
    const session = createSessionHandleMock({
      materializeVariable: vi.fn(async () => ({
        name: "B",
        className: "double",
        dtype: "double",
        shape: [1, 3],
        isGpu: true,
        residency: "gpu",
        sizeBytes: 24,
        preview: { values: [4, 5, 6], truncated: false },
        valueText: "[4 5 6]",
        valueJson: [4, 5, 6]
      }))
    });
    const harness = createHoverHarness({ session, word: "B" });
    harness.controller.updateWorkspace({
      full: true,
      version: 1,
      values: [
        {
          name: "B",
          className: "double",
          dtype: "double",
          shape: [1, 3],
          isGpu: true,
          sizeBytes: 24,
          preview: { values: [], truncated: true },
          residency: "gpu",
          previewToken: "token-b"
        }
      ]
    });
    const hover = await harness.provider.provideHover(harness.model, harness.position);
    expect(session.materializeVariable).toHaveBeenCalledTimes(1);
    expect(hover?.contents[0].value).toContain("Preview (materialized)");
    await harness.provider.provideHover(harness.model, harness.position);
    expect(session.materializeVariable).toHaveBeenCalledTimes(1);
  });
});

describe("fusion plan adapter", () => {
  it("toggles emission and notifies listeners", () => {
    const session = createSessionHandleMock();
    const onPlanChange = vi.fn();
    const adapter = createFusionPlanAdapter({ session, onPlanChange });
    adapter.setEnabled(true);
    expect(session.setFusionPlanEnabled).toHaveBeenCalledWith(true);
    const listener = vi.fn();
    const unsubscribe = adapter.subscribe(listener);
    const plan = { nodes: [], edges: [], shaders: [], decisions: [] };
    adapter.handleExecutionResult(createExecuteResult({ fusionPlan: plan }));
    expect(onPlanChange).toHaveBeenLastCalledWith(plan);
    expect(listener).toHaveBeenCalledWith(plan);
    adapter.setEnabled(false);
    expect(session.setFusionPlanEnabled).toHaveBeenCalledWith(false);
    expect(adapter.plan).toBeNull();
    expect(listener).toHaveBeenCalledTimes(2);
    unsubscribe();
    adapter.handleExecutionResult(createExecuteResult());
    expect(listener).toHaveBeenCalledTimes(2);
  });
});

describe("materializeVariable wiring", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("forwards string selectors and options to the native session", async () => {
    const spy = vi.fn(() => ({
      name: "A",
      className: "double",
      dtype: "double",
      shape: [1, 1],
      isGpu: false,
      residency: "cpu",
      sizeBytes: 8,
      preview: { values: [1], truncated: false },
      valueText: "1",
      valueJson: 1
    }));
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          materializeVariable: spy
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    const materialized = await session.materializeVariable("token-123", { limit: 64 });

    expect(spy).toHaveBeenCalledWith("token-123", { limit: 64 });
    expect(materialized.name).toBe("A");
    expect(materialized.preview?.values).toEqual([1]);
  });

  it("normalizes selector objects and clamps invalid limits", async () => {
    const spy = vi.fn(() => ({
      name: "B",
      className: "double",
      shape: [2, 2],
      dtype: "double",
      isGpu: true,
      residency: "gpu",
      preview: undefined,
      sizeBytes: undefined,
      valueText: "[]",
      valueJson: []
    }));
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          materializeVariable: spy
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    await session.materializeVariable({ previewToken: "abc-uuid", name: "ignored" }, { limit: 0 });

    expect(spy).toHaveBeenCalledWith({ previewToken: "abc-uuid" }, {});
  });
});

describe("FEA results probe and extrema wiring", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
    vi.restoreAllMocks();
  });

  it("forwards probe and extrema requests to the native session and resolves its data", async () => {
    const probeValue = {
      field_id: "modal.mode_shape",
      quantity: "displacement",
      unit: "m",
      value: 0.25,
      interpolation: "shape_functions",
      element: 4,
      nearest_node: 9,
      distance_to_element_m: 0,
    };
    const extrema = {
      field_id: "modal.mode_shape",
      quantity: "displacement",
      unit: "m",
      count: 12,
      min: { value: 0, node: 1, position_m: [0, 0, 0] },
      max: { value: 1, node: 7, position_m: [0, 0.1, 0] },
    };
    const feaResultsProbe = vi.fn(async () => probeValue);
    const feaResultsExtrema = vi.fn(async () => extrema);
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({ feaResultsProbe, feaResultsExtrema })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    const probeRequest = {
      run_id: "run-1",
      field_id: "modal.mode_shape",
      mode: 1,
      at: { element: 4, point_m: [0, 0.05, 0] as [number, number, number] },
    };
    await expect(session.feaResultsProbe(probeRequest)).resolves.toEqual(probeValue);
    expect(feaResultsProbe).toHaveBeenCalledWith(probeRequest);
    const extremaRequest = { run_id: "run-1", field_id: "modal.mode_shape", mode: 1 };
    await expect(session.feaResultsExtrema(extremaRequest)).resolves.toEqual(extrema);
    expect(feaResultsExtrema).toHaveBeenCalledWith(extremaRequest);
  });

  it("passes the operation's error envelope through and names a missing export", async () => {
    const envelope = { error_code: "RM.FEA.RESULTS_PROBE.MESH_REQUIRED", message: "mesh required" };
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession({ feaResultsProbe: vi.fn(async () => { throw envelope; }) })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    await expect(session.feaResultsProbe({ run_id: "run-1", field_id: "f", at: { node: 0 } })).rejects.toBe(envelope);
    await expect(session.feaResultsExtrema({ run_id: "run-1", field_id: "f" })).rejects.toThrow("does not expose feaResultsExtrema");
  });
});

describe("setFusionPlanEnabled", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
  });

  it("delegates to the native session", async () => {
    const spy = vi.fn();
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          setFusionPlanEnabled: spy
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    session.setFusionPlanEnabled(true);
    expect(spy).toHaveBeenCalledWith(true);
  });
});

describe("browser project handoff and lock codecs", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
  });

  it("keeps lock parsing and handoff construction in portable Rust exports", async () => {
    const lock = { schema_version: 1 };
    const handoff = { schema_version: 1, project: { graph: "fixed" } };
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession(),
      decodePackageLock: vi.fn(() => lock),
      encodePackageLock: vi.fn(() => "schema_version = 1\n"),
      handoffFromFrozenProject: vi.fn(() => handoff)
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(decodePackageLock("schema_version = 1\n")).resolves.toBe(lock);
    await expect(encodePackageLock(lock)).resolves.toBe("schema_version = 1\n");
    await expect(handoffFromFrozenProject({ graph: "fixed" })).resolves.toBe(handoff);
  });

  it("installs and preserves project revision through the session boundary", async () => {
    const install = vi.fn(() => ({ graph: "sha256:graph", sources: "sha256:sources" }));
    const clear = vi.fn();
    const revision = { graph: "sha256:graph", sources: "sha256:sources" };
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () =>
        createMockNativeSession({
          installProjectHandoff: install,
          clearProjectHandoff: clear,
          projectRevision: () => revision
        })
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    const session = await initRunMat({ enableGpu: false });
    const handoff = { schema_version: 1, project: {} };
    await expect(session.installProjectHandoff(handoff)).resolves.toEqual(revision);
    await expect(session.projectRevision()).resolves.toEqual(revision);
    await session.clearProjectHandoff();
    expect(install).toHaveBeenCalledWith(handoff);
    expect(clear).toHaveBeenCalledOnce();
  });
});

describe("canonical config authority", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
  });

  it("delegates resolve, patch, and migration to the Rust/WASM exports", async () => {
    const resolved = {
      desktop: { artifacts: { root: ".artifacts" } },
      runtime: {
        error_namespace: "RunMat",
        language: { compat: "runmat" },
        accelerate: { enabled: true },
      },
    };
    const migration = {
      source: '[desktop.artifacts]\nroot = ".artifacts"\n',
      changed: true,
      removedKeys: ["artifact_root"],
    };
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession(),
      resolveRunmatConfig: vi.fn(() => resolved),
      patchRunmatConfig: vi.fn(() => "patched"),
      migrateLegacyRunmatConfig: vi.fn(() => migration),
      migrateLegacyRunmatConfigInto: vi.fn(() => migration),
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await expect(resolveRunmatConfig("source", "toml")).resolves.toBe(resolved);
    await expect(patchRunmatConfig("source", "toml", {})).resolves.toBe(
      "patched"
    );
    await expect(
      migrateLegacyRunmatConfig("source", "toml")
    ).resolves.toBe(migration);
    await expect(
      migrateLegacyRunmatConfigInto("legacy", "canonical", "toml")
    ).resolves.toBe(migration);
  });
});

describe("signal trace helpers", () => {
  afterEach(() => {
    setSignalTraceHandler(null);
  });

  it("wraps callbacks with signal trace handler", () => {
    const handler = vi.fn((traceId: string, _name: string, fn: () => number) => {
      expect(traceId).toBe("trace-1");
      return fn();
    });
    setSignalTraceHandler(handler);
    const result = withSignalTrace("trace-1", "signal.process", () => 42);
    expect(result).toBe(42);
    expect(handler).toHaveBeenCalledTimes(1);
  });

  it("bypasses trace handler when missing", () => {
    const handler = vi.fn();
    setSignalTraceHandler(handler);
    const result = withSignalTrace(undefined, "signal.process", () => 7);
    expect(result).toBe(7);
    expect(handler).not.toHaveBeenCalled();
  });
});

describe("resetPlotState", () => {
  afterEach(() => {
    __internals.setNativeModuleOverride(null);
  });

  it("delegates to the native module", async () => {
    const spy = vi.fn();
    const native: NativeModule = {
      stringElementWireSchemaVersion: () => 1, default: async () => {},
      initRunMat: async () => createMockNativeSession(),
      resetPlotState: spy
    } as NativeModule;
    __internals.setNativeModuleOverride(native);

    await resetPlotState();

    expect(spy).toHaveBeenCalledTimes(1);
  });
});
