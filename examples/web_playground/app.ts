/**
 * @module libtpu_web_playground
 * Zero-header browser playground driving `libtpu-web` (`WebGPU` + `WGSL`, raw `DeepSea`
 * VLIW bitstream VM, and `wasm32_simd128` CPU fallback) without `COOP`/`COEP` header requirements.
 */

/**
 * Strongly-typed WGSL execution mode selector matching `WgslDispatchMode`.
 */
export type PlaygroundWgslMode =
  | "auto"
  | "fused_kernels"
  | "raw_vliw_vm"
  | "wasm_simd128";

/**
 * Strongly-typed WebGPU adapter power preference matching `WgpuPowerPreferenceKind`.
 */
export type PlaygroundPowerPreference = "high_performance" | "low_power";

/**
 * Client creation options accepted by `LibTpuWebClient.create`.
 */
export interface LibTpuWebClientOptions {
  /** Target Cloud TPU generation (`"v2"`..`"v7x"`). */
  readonly generation?: string;
  /** Virtual 3D ICI torus chip bounds (`[x, y, z]`, e.g. `[2, 2, 1]`). */
  readonly chipBounds?: readonly [number, number, number];
  /** WGSL execution backend selector. */
  readonly wgslMode?: PlaygroundWgslMode;
  /** WebGPU adapter power preference. */
  readonly powerPreference?: PlaygroundPowerPreference;
  /** Optional `SharedArrayBuffer` Web Worker shard count (`0` = single-threaded zero-header). */
  readonly workerThreads?: number;
  /** Fail with `WasmRuntimeUnsupported` instead of degrading when `crossOriginIsolated` is false. */
  readonly strictWorkerThreads?: boolean;
}

/**
 * Device-resident tensor handle backed by WebGPU `GPUBuffer` HBM or `WasmSimd128` virtual HBM.
 */
export interface LibTpuWebBufferHandle {
  /**
   * Returns the canonical OpenXLA `ElementType` string (e.g. `"BF16"`, `"F32"`, `"F8E4M3FN"`).
   *
   * @returns Uppercase OpenXLA `ElementType` mnemonic.
   */
  dtype(): string;
  /**
   * Returns the tensor dimension extents as an `Int32Array`.
   *
   * @returns Shape extents vector.
   */
  dimensions(): Int32Array;
  /**
   * Returns the physical byte footprint of the buffer.
   *
   * @returns Physical byte length.
   */
  byteLength(): number;
  /**
   * Asynchronously reads the raw device bytes back to a JavaScript `Uint8Array`.
   *
   * @returns Promise resolving to raw little-endian device bytes.
   */
  toUint8ArrayAsync(): Promise<Uint8Array>;
  /**
   * Asynchronously unpacks any of the 29 OpenXLA `ElementType`s into an IEEE-754 `Float32Array`.
   *
   * @returns Promise resolving to decoded `Float32Array` values.
   */
  toFloat32ArrayAsync(): Promise<Float32Array>;
}

/**
 * Compiled StableHLO / Pallas Mosaic / XLA HLO executable exposing WGSL and VLIW introspection.
 */
export interface LibTpuWebExecutableHandle {
  /**
   * Formats the lowered Low-Level Optimizer (`LLO`) VLIW schedule.
   *
   * @returns Multi-line LLO schedule text.
   */
  disassembleLlo(): string;
  /**
   * Disassembles generation-encoded binary `DeepSea` `IMEM` bundles (`jfc`..`iwc`).
   *
   * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
   * @returns Multi-line binary VLIW disassembly text.
   */
  disassembleDeepseaImem(generation: string): string;
  /**
   * Encodes the executable into authentic binary `DeepSea` `IMEM` bytes (`HighwayHash64`-tagged).
   *
   * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
   * @returns Raw `HighwayHash64`-tagged `IMEM` byte stream.
   */
  encodeDeepseaImem(generation: string): Uint8Array;
  /**
   * Emits the lowered `WgslExecutableBundleProto` JSON including all `@compute` WGSL shader stages.
   *
   * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
   * @param wgslMode - Active `PlaygroundWgslMode`.
   * @returns Canonical `ProtoJSON` of `WgslExecutableBundleProto`.
   */
  compiledWgslStages(generation: string, wgslMode: PlaygroundWgslMode): string;
  /**
   * Returns compiled HBM/VMEM/SMEM/CMEM footprint statistics as JSON.
   *
   * @returns JSON summary of memory space usage.
   */
  memoryStats(): string;
  /**
   * Serializes the executable into wire-compatible `LTPUEXEC` / `TpuSerializedExecutableProto` bytes.
   *
   * @returns Serialized AOT executable bytes.
   */
  serializeExecutable(): Uint8Array;
}

/**
 * Result of executing raw binary `DeepSea` TensorCore + `SparseCore` bitstreams inside the WGSL VM.
 */
export interface LibTpuRawImemExecutionResult {
  /** Output device buffer handles populated by the in-WGSL VLIW VM. */
  readonly outputs: readonly LibTpuWebBufferHandle[];
  /** Canonical ProtoJSON of `WgslVliwVmExecutionSummaryProto` (`cycles_elapsed`, `tc_bundles_retired`, etc.). */
  readonly summaryJson: string;
}

/**
 * Top-level `wasm-bindgen` `LibTpuWebClient` contract loaded dynamically from `pkg/libtpu_web.js`.
 */
export interface LibTpuWebClientHandle {
  /**
   * Compiles textual or bytecode StableHLO / VHLO / Shardy / Mosaic / HLO into an executable.
   *
   * @param source - Textual MLIR/HLO string or MLIR Bytecode `Uint8Array`.
   * @returns Lowered `LibTpuWebExecutableHandle`.
   */
  compile(source: string | Uint8Array): LibTpuWebExecutableHandle;
  /**
   * Allocates and uploads a typed buffer from `Float32Array` values (quantizing to target `dtype`).
   *
   * @param values - Host `Float32Array` elements.
   * @param dims - Tensor shape extents (`Int32Array`).
   * @param dtype - Target OpenXLA `ElementType` mnemonic.
   * @param deviceId - Target logical TPU device ordinal (`0..N`).
   * @returns Device-resident `LibTpuWebBufferHandle`.
   */
  bufferFromFloat32(
    values: Float32Array,
    dims: Int32Array,
    dtype: string,
    deviceId: number,
  ): LibTpuWebBufferHandle;
  /**
   * Allocates and uploads raw packed bytes for any of the 29 OpenXLA `ElementType`s.
   *
   * @param bytes - Packed little-endian tensor payload.
   * @param dims - Tensor shape extents (`Int32Array`).
   * @param dtype - Target OpenXLA `ElementType` mnemonic.
   * @param deviceId - Target logical TPU device ordinal (`0..N`).
   * @returns Device-resident `LibTpuWebBufferHandle`.
   */
  bufferFromBytes(
    bytes: Uint8Array,
    dims: Int32Array,
    dtype: string,
    deviceId: number,
  ): LibTpuWebBufferHandle;
  /**
   * Executes a compiled program asynchronously on WebGPU + WGSL or `wasm32_simd128` fallback.
   *
   * @param executable - Compiled `LibTpuWebExecutableHandle`.
   * @param inputs - Ordered input device buffers.
   * @param donateInputIndices - Optional zero-based input indices donated in-place.
   * @returns Promise resolving to output device buffer handles.
   */
  executeAsync(
    executable: LibTpuWebExecutableHandle,
    inputs: readonly LibTpuWebBufferHandle[],
    donateInputIndices?: Uint32Array,
  ): Promise<readonly LibTpuWebBufferHandle[]>;
  /**
   * Executes raw binary `jfc`..`iwc` + `SparseCore` V2/V3 bitstreams directly inside the WGSL VM.
   *
   * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
   * @param imemBytes - Raw `TensorCore` VLIW `IMEM` bitstream.
   * @param scImemBytes - Optional raw `SparseCore` `V2`/`V3` bitstream.
   * @param inputs - Input device buffer handles.
   * @param outputByteLengths - Expected byte lengths of output buffers.
   * @returns Promise resolving to `LibTpuRawImemExecutionResult`.
   */
  executeRawImemAsync(
    generation: string,
    imemBytes: Uint8Array,
    scImemBytes: Uint8Array,
    inputs: readonly LibTpuWebBufferHandle[],
    outputByteLengths: Uint32Array,
  ): Promise<LibTpuRawImemExecutionResult>;
  /**
   * Queries the 194,929-entry Cloud TPU hardware CSR catalog by generation and substring.
   *
   * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
   * @param query - Case-insensitive CSR path substring filter.
   * @returns JSON array of matching CSR descriptors.
   */
  lookupCsr(generation: string, query: string): string;
  /**
   * Reconstructs `.proto` source from the embedded 741-file `DescriptorPool`.
   *
   * @param fullMessageName - Fully-qualified protobuf message name.
   * @returns Reconstructed `.proto` schema definition string.
   */
  emitProtoSchema(fullMessageName: string): string;
  /**
   * Transcodes binary protobuf bytes to canonical ProtoJSON via `prost-reflect`.
   *
   * @param fullMessageName - Fully-qualified protobuf message name.
   * @param binaryBytes - Wire-encoded protobuf payload.
   * @returns Canonical `ProtoJSON` string.
   */
  transcodeProtoJson(fullMessageName: string, binaryBytes: Uint8Array): string;
  /**
   * Returns canonical ProtoJSON of `WebGpuAdapterTelemetryProto`.
   *
   * @returns Canonical `ProtoJSON` telemetry string.
   */
  adapterTelemetry(): string;
  /**
   * Harvests `tensorflow.profiler.XSpace` binary protobuf bytes ready for `ui.perfetto.dev`.
   *
   * @returns Wire-encoded `XSpace` protobuf bytes.
   */
  collectXSpaceProtobuf(): Uint8Array;
}

/**
 * Module namespace exported by `wasm-pack build --target web crates/libtpu-web`.
 */
export interface LibTpuWebWasmModule {
  /**
   * Initializes the `.wasm` module from an optional URL or `BufferSource`.
   *
   * @param moduleOrPath - Optional `.wasm` URL, `RequestInfo`, or binary source.
   * @returns Promise resolving once WebAssembly instantiation completes.
   */
  default(moduleOrPath?: string | URL | RequestInfo): Promise<unknown>;
  /** Static factory namespace for `LibTpuWebClient`. */
  readonly LibTpuWebClient: {
    /**
     * Creates an initialized `LibTpuWebClientHandle`.
     *
     * @param options - Optional `LibTpuWebClientOptions` configuration.
     * @returns Promise resolving to an active `LibTpuWebClientHandle`.
     */
    create(options?: LibTpuWebClientOptions): Promise<LibTpuWebClientHandle>;
  };
}

/**
 * Default StableHLO + Shardy (`2x2x1` virtual `v6e` Trillium) contraction + transcendental program.
 */
export const DEFAULT_PLAYGROUND_STABLEHLO: string = `module @web_tpu_v6e_demo {
  sdy.mesh @mesh_2x2 = <["x"=2, "y"=2]>
  func.func @main(
    %lhs: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2x2, [{"x"}, {}]>},
    %rhs: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2x2, [{}, {"y"}]>}
  ) -> tensor<4x4xf32> {
    %dot = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %act = stablehlo.tanh %dot : tensor<4x4xf32>
    return %act : tensor<4x4xf32>
  }
}`;

/**
 * Looks up a required DOM element by ID and validates its runtime constructor.
 *
 * @param id - HTML element `id` attribute.
 * @param ctor - Expected DOM element constructor (`HTMLTextAreaElement`, `HTMLSelectElement`, etc.).
 * @returns Strongly-typed DOM element reference.
 * @throws {Error} When the element is absent or has an unexpected tag type.
 */
export function requireDomElement<T extends HTMLElement>(
  id: string,
  ctor: new () => T,
): T {
  const el = document.getElementById(id);
  if (!(el instanceof ctor)) {
    throw new Error(`Required playground DOM element '#${id}' is missing`);
  }
  return el;
}

/**
 * Triggers a browser file download of `bytes` as `filename` (e.g. `libtpu_web_xspace.pb`).
 *
 * @param filename - Suggested download filename.
 * @param bytes - Binary payload (`Uint8Array`) to save.
 */
export function triggerBinaryDownload(
  filename: string,
  bytes: Uint8Array,
): void {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

/**
 * Executes a full compile -> WGSL inspection -> fused/raw-VLIW execution -> `XSpace` capture workflow.
 *
 * @param wasmMod - Loaded `libtpu-web` WebAssembly ES module.
 * @param mlirSource - Textual StableHLO / Pallas Mosaic / HLO program source.
 * @param generation - Target Cloud TPU generation (`"v2"`..`"v7x"`).
 * @param wgslMode - Selected WGSL or `wasm32_simd128` execution mode.
 * @returns Structured diagnostic strings for UI rendering.
 */
export async function runPlaygroundSession(
  wasmMod: LibTpuWebWasmModule,
  mlirSource: string,
  generation: string,
  wgslMode: PlaygroundWgslMode,
): Promise<{
  readonly telemetryJson: string;
  readonly wgslBundleJson: string;
  readonly deepseaDisasm: string;
  readonly outputValues: Float32Array;
  readonly rawVmSummaryJson: string;
  readonly xspaceBytes: Uint8Array;
}> {
  const client = await wasmMod.LibTpuWebClient.create({
    generation,
    chipBounds: [2, 2, 1],
    wgslMode,
    powerPreference: "high_performance",
  });
  const exe = client.compile(mlirSource);
  const wgslBundleJson = exe.compiledWgslStages(generation, wgslMode);
  const deepseaDisasm = exe.disassembleDeepseaImem(generation);

  const lhsData = new Float32Array(16);
  const rhsData = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    lhsData[i] = (i + 1) * 0.125;
    rhsData[i] = i % 5 === 0 ? 1.0 : 0.25;
  }
  const shape4x4 = new Int32Array([4, 4]);
  const lhsBuf = client.bufferFromFloat32(lhsData, shape4x4, "F32", 0);
  const rhsBuf = client.bufferFromFloat32(rhsData, shape4x4, "F32", 0);

  const outputs = await client.executeAsync(exe, [lhsBuf, rhsBuf]);
  const firstOut = outputs[0];
  const outputValues =
    firstOut !== undefined
      ? await firstOut.toFloat32ArrayAsync()
      : new Float32Array(0);

  const rawImem = exe.encodeDeepseaImem(generation);
  const rawVmRes = await client.executeRawImemAsync(
    generation,
    rawImem,
    new Uint8Array(0),
    [lhsBuf, rhsBuf],
    new Uint32Array([64]),
  );

  return {
    telemetryJson: client.adapterTelemetry(),
    wgslBundleJson,
    deepseaDisasm,
    outputValues,
    rawVmSummaryJson: rawVmRes.summaryJson,
    xspaceBytes: client.collectXSpaceProtobuf(),
  };
}

/**
 * Attaches UI event listeners when `index.html` finishes loading in a browser environment.
 *
 * @param wasmEntryPath - Relative ES module path to the generated `libtpu_web.js` glue script.
 */
export async function bootBrowserPlayground(
  wasmEntryPath = "./pkg/libtpu_web.js",
): Promise<void> {
  const editor = requireDomElement("mlir-source", HTMLTextAreaElement);
  const genSelect = requireDomElement("tpu-generation", HTMLSelectElement);
  const modeSelect = requireDomElement("wgsl-mode", HTMLSelectElement);
  const runBtn = requireDomElement("run-btn", HTMLButtonElement);
  const traceBtn = requireDomElement("download-xspace-btn", HTMLButtonElement);
  const outPre = requireDomElement("output-panel", HTMLPreElement);
  const wgslPre = requireDomElement("wgsl-panel", HTMLPreElement);
  const vliwPre = requireDomElement("vliw-panel", HTMLPreElement);

  editor.value = DEFAULT_PLAYGROUND_STABLEHLO;
  let latestXSpace: Uint8Array = new Uint8Array(0);

  const dynamicImport = new Function(
    "p",
    "return import(p);",
  ) as (path: string) => Promise<LibTpuWebWasmModule>;
  const wasmMod = await dynamicImport(wasmEntryPath);
  await wasmMod.default();

  const parseMode = (raw: string): PlaygroundWgslMode => {
    if (
      raw === "fused_kernels" ||
      raw === "raw_vliw_vm" ||
      raw === "wasm_simd128"
    ) {
      return raw;
    }
    return "auto";
  };

  runBtn.addEventListener("click", () => {
    void (async () => {
      outPre.textContent = "Compiling & dispatching on WebGPU / WGSL...";
      try {
        const result = await runPlaygroundSession(
          wasmMod,
          editor.value,
          genSelect.value,
          parseMode(modeSelect.value),
        );
        latestXSpace = result.xspaceBytes;
        outPre.textContent =
          `Output [4x4]: [${Array.from(result.outputValues)
            .map((v) => v.toFixed(5))
            .join(", ")}]\n\n` +
          `Raw WGSL VLIW VM Summary:\n${result.rawVmSummaryJson}\n\n` +
          `Adapter Telemetry:\n${result.telemetryJson}`;
        wgslPre.textContent = result.wgslBundleJson;
        vliwPre.textContent = result.deepseaDisasm;
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : String(err);
        outPre.textContent = `Execution Error:\n${msg}`;
      }
    })();
  });

  traceBtn.addEventListener("click", () => {
    if (latestXSpace.byteLength > 0) {
      triggerBinaryDownload("libtpu_web_xspace.pb", latestXSpace);
    }
  });
}
