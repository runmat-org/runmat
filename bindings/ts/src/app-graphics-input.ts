/** Focus on the selected single-line editor. Bounds are canvas backing pixels. */
export interface AppGraphicsEditorFocus {
  readonly generation: number;
  readonly bounds: readonly [number, number, number, number];
  readonly value: string;
  readonly placeholder: string;
  readonly contextMenu?: boolean | undefined;
}

export interface AppEditorContextContacts {
  readonly press: readonly [number, number];
  readonly release: readonly [number, number];
}

export type AppEditorContextTrigger =
  | AppEditorContextContacts
  | { readonly kind: "keyboard" };

export type AppEditorContextClosure = "hidden" | "retired";

export interface AppEditorContextPopup {
  readonly closed: Promise<AppEditorContextClosure>;
}

export type AppGraphicsEditorEvent =
  | { kind: "draft"; text: string }
  | { kind: "compositionStarted" }
  | { kind: "compositionCommitted"; text: string }
  | { kind: "compositionCancelled" }
  | { kind: "cancel" }
  | { kind: "commit"; text: string; reason: "enter" | "blur" };

/** Draft receipts leave the editor open; only a committed receipt confirms a changed value. */
export type AppGraphicsEditorReceipt =
  | "focusStateChanged"
  | "draftUnobserved"
  | "draftObserved"
  | "unchanged"
  | "rejected"
  | "committed";

export interface AppGraphicsEditorHandler {
  begin(x: number, y: number): Promise<AppGraphicsEditorFocus | null>;
  input(focusGeneration: number, event: AppGraphicsEditorEvent): Promise<AppGraphicsEditorReceipt>;
  /** Returns a watcher only after the original focus's popup was painted. */
  openContext?(focusGeneration: number, trigger: AppEditorContextTrigger): Promise<AppEditorContextPopup | null>;
}

/** An editor sideband bound to the originally captured command and attachment. */
export interface ActiveAppGraphicsEditorHandler extends AppGraphicsEditorHandler {
  readonly runGeneration: number;
  readonly surfaceEpoch: number;
}

const U32_MAX = 0xffff_ffff;
// Match the single-line Wasm editor decoder and MAX_APP_CONTROL_TEXT_BYTES.
const EDITOR_TEXT_BYTES = 4_096;

function objectRecord(value: unknown): Record<string, unknown> | undefined {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined;
}

export function validateAppGraphicsSurface(surfaceId: number): void {
  if (!Number.isInteger(surfaceId) || surfaceId < 0 || surfaceId > U32_MAX) {
    throw new Error("The selected app editor requires a valid surface ID.");
  }
}

export function isAppGraphicsGeneration(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value > 0 && value <= U32_MAX;
}

export function parseActiveAppGraphicsSelection(value: unknown): Pick<
  ActiveAppGraphicsEditorHandler, "runGeneration" | "surfaceEpoch"
> {
  const record = objectRecord(value);
  const runGeneration = record?.runGeneration;
  const surfaceEpoch = record?.surfaceEpoch;
  if (!isAppGraphicsGeneration(runGeneration) || !isAppGraphicsGeneration(surfaceEpoch)) {
    throw new Error("The selected app input did not return valid generation identities.");
  }
  return { runGeneration, surfaceEpoch };
}

function finitePixel(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(Math.fround(value));
}

function isBoundedLine(value: unknown): value is string {
  if (typeof value !== "string" || value.length > EDITOR_TEXT_BYTES) return false;
  let bytes = 0;
  for (let i = 0; i < value.length; i++) {
    const unit = value.charCodeAt(i);
    if (unit === 0 || unit === 10 || unit === 13) return false;
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const low = value.charCodeAt(++i);
      if (!(low >= 0xdc00 && low <= 0xdfff)) return false;
      bytes += 4;
    } else {
      if (unit >= 0xdc00 && unit <= 0xdfff) return false;
      bytes += unit < 0x80 ? 1 : unit < 0x800 ? 2 : 3;
    }
    if (bytes > EDITOR_TEXT_BYTES) return false;
  }
  return true;
}

function parseFocus(value: unknown): AppGraphicsEditorFocus | null {
  if (value === null) return null;
  const record = objectRecord(value);
  const generation = record?.generation;
  const bounds = record?.bounds;
  const text = record?.value;
  const placeholder = record?.placeholder;
  const contextMenu = record?.contextMenu;
  const [left, top, right, bottom] = Array.isArray(bounds) && bounds.length === 4 ? bounds : [];
  if (!isAppGraphicsGeneration(generation) ||
      !finitePixel(left) || !finitePixel(top) || !finitePixel(right) || !finitePixel(bottom) ||
      right <= left || bottom <= top || !isBoundedLine(text) || !isBoundedLine(placeholder)
      || (contextMenu !== undefined && typeof contextMenu !== "boolean")) {
    throw new Error("The selected app editor returned an invalid focus.");
  }
  return {
    generation, bounds: [left, top, right, bottom], value: text, placeholder,
    ...(contextMenu === undefined ? {} : { contextMenu }),
  };
}

function selectedEditorEvent(value: unknown): AppGraphicsEditorEvent {
  const record = objectRecord(value);
  if (!record) throw new Error("Unsupported selected app editor event.");
  const kind = record.kind;
  switch (kind) {
    case "compositionStarted":
    case "compositionCancelled":
    case "cancel":
      return { kind };
    case "draft":
    case "compositionCommitted":
    case "commit": {
      const text = record.text;
      if (!isBoundedLine(text)) {
        throw new Error("The selected app editor requires bounded, valid single-line text.");
      }
      if (kind !== "commit") return { kind, text };
      const reason = record.reason;
      if (reason === "enter" || reason === "blur") return { kind, reason, text };
      throw new Error("The selected app editor commit requires an enter or blur reason.");
    }
    default:
      throw new Error("Unsupported selected app editor event.");
  }
}

function parseReceipt(value: unknown, kind: AppGraphicsEditorEvent["kind"]): AppGraphicsEditorReceipt {
  switch (kind) {
    case "draft":
    case "compositionCommitted":
      if (value === "draftUnobserved" || value === "draftObserved") return value;
      break;
    case "commit":
      if (value === "unchanged" || value === "rejected" || value === "committed") return value;
      break;
    default:
      if (value === "focusStateChanged") return value;
  }
  throw new Error("The selected app editor returned an invalid receipt for this event.");
}

export function bindAppGraphicsEditor(
  ensureActive: () => void,
  begin: (x: number, y: number) => unknown,
  input: (focusGeneration: number, event: AppGraphicsEditorEvent) => Promise<unknown>,
  openContext?: (focusGeneration: number, trigger: AppEditorContextTrigger) => Promise<unknown>,
): AppGraphicsEditorHandler {
  return {
    async begin(x, y) {
      ensureActive();
      if (!finitePixel(x) || !finitePixel(y)) {
        throw new Error("The selected app editor requires finite canvas coordinates.");
      }
      const focus = parseFocus(begin(x, y));
      ensureActive();
      return focus;
    },
    async input(focusGeneration, event) {
      ensureActive();
      if (!isAppGraphicsGeneration(focusGeneration)) {
        throw new Error("The selected app editor requires a valid focus generation.");
      }
      const selected = selectedEditorEvent(event);
      const kind = selected.kind;
      ensureActive();
      const receipt = await input(focusGeneration, selected);
      ensureActive();
      return parseReceipt(receipt, kind);
    },
    ...(openContext ? {
      async openContext(focusGeneration, trigger) {
        ensureActive();
        if (!isAppGraphicsGeneration(focusGeneration)) {
          throw new Error("The focused editor requires a valid focus generation.");
        }
        const record = objectRecord(trigger);
        const isPoint = (point: unknown): point is readonly [number, number] =>
          Array.isArray(point) && point.length === 2 && point.every(finitePixel);
        let selected: AppEditorContextTrigger;
        if (record?.kind === "keyboard" && Object.keys(record).length === 1) {
          selected = { kind: "keyboard" };
        } else if (record && !("kind" in record) && Object.keys(record).length === 2
          && isPoint(record.press) && isPoint(record.release)) {
          selected = {
            press: [record.press[0], record.press[1]], release: [record.release[0], record.release[1]],
          };
        } else {
          throw new Error("The focused editor requires two exact canvas contacts.");
        }
        const result = await openContext(focusGeneration, selected);
        ensureActive();
        if (result === null) return null;
        const closed = objectRecord(result)?.closed;
        if (!(closed instanceof Promise)) throw new Error("The selected popup returned no close observer.");
        return { closed: closed.then((state: unknown) => {
          if (state === "hidden" || state === "retired") return state;
          throw new Error("The selected popup returned an invalid closure receipt.");
        }) };
      },
    } : {}),
  };
}
