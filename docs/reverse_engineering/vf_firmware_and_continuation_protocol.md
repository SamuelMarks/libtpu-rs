# Lifted SR-IOV VF `FirmwareQueue`, `PXC` `UHI`, & `ContinuationQueue` Protocol

- **Source Binary SHA-256**: `b9450617b45e9e0939d82199cb2e660d49d9ea4bd57ff357502ee8eb09cd1f1d`
- **Source Binary Size**: `477323520` bytes

## 1. SR-IOV VF `FirmwareQueueOffsets` (`BAR0`)

| Family | Gen | Base | Control | Status | Size | Cmd Hi/Lo | Resp Hi/Lo | State Hi/Lo |
|---|---|---|---|---|---|---|---|---|
| `vlc` | `v5e` | `0x00010000` | `0x00010000` | `0x00010004` | `0x0001000c` | `0x00010010`/`0x00010014` | `0x00010020`/`0x00010024` | `0x00010030`/`0x00010034` |
| `vfc` | `v5p` | `0x00010000` | `0x00010000` | `0x00010004` | `0x0001000c` | `0x00010010`/`0x00010014` | `0x00010020`/`0x00010024` | `0x00010030`/`0x00010034` |
| `glc` | `v6e` | `0x00004080` | `0x00004080` | `0x00004084` | `0x0000408c` | `0x00004090`/`0x00004094` | `0x000040a0`/`0x000040a4` | `0x000040b0`/`0x000040b4` |
| `gfc` | `v7x` | `0x00004080` | `0x00004080` | `0x00004084` | `0x0000408c` | `0x00004090`/`0x00004094` | `0x000040a0`/`0x000040a4` | `0x000040b0`/`0x000040b4` |

## 2. `v4` (`Pufferfish`) `Gasket` `BAR2` `HostQueue` & `UHI` Layout

- `21` queues at `BAR2 + 0x00080000 + idx * 0x00020000` (`Debug=0`, `DirectWrite=1`, `Magic=2..3`, `Infeed=4..13`, `Outfeed=14..20`).
- `UhiSyncFlag`: `BAR2 + 0x01280000` (`8`-B stride); `UhiSyncFlagInterrupts`: `BAR2 + 0x01bb0000`.

## 3. `ReservedSmem` (`[262117..262144)`) & `ContinuationQueue` Calling Convention

- `TensorCore` `SMEM` (`262,144` words = `1 MiB`): `USER` occupies `[21..262117)` (`user_end = 262,117`), `ReservedSmem` occupies `[262,117..262,144)` (`27` words).
- Kernel parameters sit at `SMEM[262116 - param_idx]`; completion updates `completion_state_sync_flag` (`507` on `v4`, `505` on `v5e`/`v5p`/`v6e`, `4089` on `v7x`), raises `Vint(1)`, and executes `EmitContinuationTailcall` into `IMEM PC = 0`.
