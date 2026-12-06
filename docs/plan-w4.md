# Week 4 plan — CPU core and GPU core

Last implementation week from the proposal and `LLM_CONTEXT.md`. Week 3 shipped the first hybrid on `circle_box_scene`. This week replaces the empty-tile fallback, meets the demo scene gate, and produces the 1.5× RMSE number.

**Must ship**

1. Empty tiles share **one** operator. Pass C no longer walks empty pixels straight to the tank wall.
2. Gate scene has **≥ 3 obstacles**, **≥ 2 kinds**, and **≥ 1 non-convex** body. Height is visible around all of them. Pass D still rotates phase with Pass A/B idle.
3. Change Dirichlet → Pass B + Pass C only. Add or move an obstacle → re-estimate **only** co-edges that touch the changed shape. Shared empty operator stays.
4. Ablations: walks/bucket `{64, 256, 1024}` and tile res `{4, 8, 16}` at fixed `k`. Hybrid relative RMSE vs pure Walk on Stars is **≥ 1.5× lower** at equal per-pixel walk count. Window shows that error graph.

**Owners**

| Person | Core |
|---|---|
| รวินท์ โกศล | Shared empty operator, `I − Q` assembly, local dirty set, ablation / RMSE, error-plot SSBO |
| ณัฐนันท์ จึงธนศิริกูล | GPU Pass A (unique + one empty tile), dirty dispatch, Dirichlet / move keys, Pass C without fallback, Pass D overlay, ms before/after |

Week 5 stays out of this week: README clone→build polish, `v1.0`, video, report, GitHub Pages, and the 10-minute demo talk.

---

## Where week 3 stopped

CPU has co-edge Pass A (`build_pass_a_histogram`), Pass B (`solve_pass_b`), Pass C (`evaluate_pass_c_field`), and `./build/hybrid-check`. GPU Pass A / B / C / D run in the window. Histogram and Pass C GPU vs CPU relative RMSE are gated at `1e-2` on `circle_box_scene`. Phase animation is already in `pass_d.frag` (`height = Re(u · e^{-iφ})`). First-frame ms on the M5: Pass A 0.435, Pass B 0.007, Pass C 39.517, Pass D 0.144. RenderDoc has no macOS/MoltenVK capture; do not invent one.

Empty co-edges are `SharedEmpty` with **no slot**. Walks that exit through them return `CoEdgeExitKind::None` and add nothing. Pass C pixels in `!touches_obstacle` tiles skip the tile cap and walk to Dirichlet. That fallback is labeled in `hybrid-check` and in `PassCField::empty_tile_pixels`. Delete it this week.

`dirichlet_on_boundary` is hardcoded `1 − x/W`. The window has no keys. Default window is 720² with **1** Pass C walk/pixel. Pass C is the bottleneck.

`make_example_scene` is already the week 4 gate scene (bitten circle + box + rounded box). Week 3 kept it off the hybrid agreement run because that gate was the simpler convex pair. Do not add `make_week4_scene`.

---

## Freeze on day 1 (shared contract)

Both cores implement this layout. Change it only together.

**Scene.** `make_example_scene` as it stands in `src/algo/sdf.cpp` (do not retune poses). Unit tank, four SDF nodes, three bodies:

| Body | Kind | Pose (already in code) |
|---|---|---|
| Bitten circle | non-convex (circle **difference** circle) | circle `(0.3, 0.5)` r `0.12` minus circle `(0.12, 0.32)` r `0.2` |
| Box | convex box | center `(0.8, 0.72)`, half-extents `(0.1, 0.07)` |
| Rounded box | convex rounded box | center `(0.7, 0.12)`, half-extents `(0.08, 0.05)`, radius `0.03` |

That is ≥3 obstacles, ≥2 kinds (circle, box, rounded box), ≥1 non-convex. Zero-Neumann on every obstacle. `helmholtz-check` already uses this scene. Outer Dirichlet `g(x) = α (1 − x/W)` with default `α = 1`. Same `dirichlet_on_boundary` in FDM, walkers, and shaders. `circle_box_scene` stays as the week-3 regression only.

**Grid.** Default `4×4`. Ablation also runs `8×8` and `16×16`. Tile size changes the shared empty operator; obstacle motion does not.

**Walk / weight / seeds.** Unchanged from week 3: `walk_step`, LCG, Neumann `2*eps` along the gradient, `1/J₀(kr)`, fail if `|J₀| < 1e-6`. `k = 2`, `radius_cap = 0.15`, `eps = 1e-4`, `max_steps = 64`. `seed = seed0 + slot` then `+ walk_index`. CPU and GPU start from the same `seed0`.

**Two slot indices on every co-edge**

| Field | Who gets it | Meaning |
|---|---|---|
| `interface_slot` | **every** co-edge, including `SharedEmpty` | Unknown in `(I − Q) u = b`. Dense index `0 .. N−1` in `TileGrid::build` order (vertical, then horizontal). |
| `histogram_slot` | obstacle-touching co-edges only | Unique Pass A row. Empty co-edges stay `nullopt`. |

Pass A Monte Carlo cost follows `histogram_slot` count (obstacles) plus **four** sides of one empty tile. System size follows `interface_slot` count (all co-edges). That is the WoDS split: walks grow with obstacles, `I − Q` grows with the grid.

**Histogram (option B).** GPU unique Pass A writes an `N × (N+1)` `ivec2` buffer (`N = interface_slots`). Row `s` is the source edge’s `interface_slot`, dest `t` is the hit edge’s `interface_slot`, and Dirichlet `b[s]` sits at column `N`. Dispatch is still only packed unique (`histogram_slot`) edges; they atomic-add into row `interface_slot`. Empty source rows stay zero until CPU stamps `Q_empty`. Frame fields: `slot_count` = packed unique / dispatch, `interface_count` = `N`. Week 3 still writes compact `S_obs × (S_obs+1)` until both cores switch dests together.

**TileSide / `Q_empty`.** Local sides are **0 left, 1 right, 2 bottom, 3 top** (`hwods::TileSide`). The representative empty tile is `[0, W/nx] × [0, H/ny]` (`empty_operator_tile_size`), `node_count = 0`.

**Dirichlet scale `α`.** `dirichlet_on_boundary(x, y, W, alpha)` with default `alpha = 1`. Pass A and Pass C Frames carry `float alpha`. Shaders write `alpha * (1 - x/W)`. Changing `[` `]` only rescales `b` and re-solves Pass B; do not re-run Pass A.

**Shared empty operator `Q_empty`.** One representative empty rectangle of size `(W/nx, H/ny)` with no SDF nodes. From each of its 4 sides (left, right, bottom, top), `walks_per_bucket` Helmholtz walks, star radius capped by that tile. Accumulate a 4×4 real-then-imag matrix: `Q_empty[s, t]` = mean total weight of walks that start on side `s` and exit side `t`. Store as `vec2`. Estimate **once** per tile size; reuse for every empty tile.

Stamp into the global system on CPU:

- Empty source co-edge `e`: average the two adjacent tiles, each at half weight. On a tile `T`, local side `s` maps to `e`. For each dest side `t` of `T`:
  - dest is a co-edge → add `½ Q_empty[s, t]` to `Q[interface(e), interface(dest)]`
  - dest is a tank wall → add `½ Q_empty[s, t] * g(midpoint of that wall segment)` to `b[interface(e)]`
- One tile alone only meets the right and top walls, so `u = 1 − x` solves low. The average is what passes the empty-tank gate.
- Obstacle source rows come from Pass A as today, except an exit through `SharedEmpty` is a **CoEdge** hit whose `dest_slot` is that edge’s `interface_slot`. No more `None` on empty edges.

**Pass B.** CPU only. Assemble dense `(I − Q)` over **all** `interface_slot`s and solve. Upload `u` as the existing `InterfaceValues` SSBO (`vec2`, length `N`). Dirichlet change with the same `Q`: `b ← (α_new / α_old) * b` because `g` is linear in `α`, then solve again. Do not re-run Pass A.

**Pass C.** Every water pixel walks **inside its tile** to a co-edge or the tank wall. Co-edge exit: `weight * u[interface_slot]`. Dirichlet exit: `weight * g(x)`. Delete `skip_tile_boundary` / `empty_tile_pixels`. Empty tiles use the same shader path as obstacle tiles; they just have no Neumann hits.

**Pure WoS (equal budget).** Same `walks_per_pixel` as Pass C, but each walk ignores tiles and continues to tank Dirichlet (today’s empty-tile fallback, applied to every pixel). CPU: `estimate_wos_field`. GPU: Pass C with a `uint skip_tiles` flag, default 0. RMSE ratio is `rmse(pure, FDM) / rmse(hybrid, FDM)` on water cells, same grid, same seed family. Gate: ratio **≥ 1.5**. Also print total steps (Pass A buckets + Pass C pixels vs pure-WoS pixels) and mean steps to first exit; those are report numbers, not the 1.5× gate.

**Pass D.** Phase from frame time. Vsync off. Pass A/B idle while `α` and the SDF are unchanged. Bottom strip (about 80 px) draws the error graph from an `ErrorPlot` SSBO: triples `(walks, rmse_hybrid, rmse_wos)` for `{64, 256, 1024}`. If the SSBO is empty (no ablation run yet), hide the strip.

**Interactive (GLFW, no ImGui)**

| Input | What runs |
|---|---|
| `[` `]` | `α ← clamp(α ± 0.1, 0, 2)`. Rescale `b`, Pass B, Pass C. Log `passes=B,C`. |
| WASD | Translate the **box** (SDF node index 2) by `0.02`, keep it inside the tank. Rebuild tiles. Pass A **only** on co-edges whose `touches_obstacle` bit flipped or stayed set on a tile that contains the box’s old or new AABB. Restamp empty rows from the cached `Q_empty`. Pass B, Pass C. Log `passes=A-local,B,C` and the dirty slot count. |
| `R` | Reset pose and `α = 1`, full Pass A (unique + empty) + B + C. |
| Phase | nothing else |

Move the box, not a circle: the first two nodes are one CSG difference, and translating only one of them changes the bite. Do not re-estimate `Q_empty` on WASD. Do not re-estimate unique rows of tiles that never touched the moving box.

**Window timing point.** One run at **1080p**, Pass C **4** walks/pixel, `4×4` tiles, `α = 1`, `make_example_scene`. That is the Pass C row in the ms table. Keep 720² / 1 walk for day-to-day iteration.

---

## CPU core

1. **`interface_slot`.** `TileGrid::build` assigns a dense index to every co-edge. `histogram_slot` policy is unchanged. Unit-test: empty tank `2×2` has 4 co-edges, 4 interface slots, 0 histogram slots.
2. **`Q_empty`.** New functions next to `build_pass_a_histogram`: `estimate_empty_tile_operator` (4×4) and `stamp_empty_operator(hist, grid, Q_empty, α)`. Walks use the same `walk_from_co_edge` path with a synthetic empty tile (no SDF, same `dx, dy`). Two distant empty tiles in an empty tank must stamp equal rows up to `1e-2` relative RMSE.
3. **Pass A dest fix.** `walk_from_co_edge`: hitting an unslotted-for-histogram edge returns `CoEdge` + `interface_slot`, not `None`. `build_pass_a_histogram` writes unique rows into an `N × N` matrix (`N = interface count`), not `S_obs × S_obs`. Then stamp empty rows. `unpack_pass_a_fixed_bins` grows with `N`.
4. **`dirichlet_on_boundary(x, y, W, α)`.** Default `α = 1` so week-2/3 checks do not move. FDM, Pass A `b`, Pass C, and the empty-operator stamp all take `α`. Test: empty tank, `k = 0`, `α = 0.5`, Pass B midpoints match `0.5 (1 − x)`.
5. **Dirty set.** `dirty_histogram_slots(grid_before, grid_after, moved_aabb)` → list of `histogram_slot`s. Test: translating the example-scene box does not mark co-edges of a tile that stays empty; `Q_empty` bytes are unchanged.
6. **CPU Pass C.** Remove the empty-tile fallback. Empty-tank Laplace with the shared operator (not the fallback) still matches `u = 1 − x` within 1% at `k = 0`. Week-3 `empty_tile_pixels` assertion is replaced by “all water pixels used a tile-capped walk”.
7. **`scripts/ablation_check.cpp`.** `make_example_scene`. Prints, and writes `build/ablation.csv` for Pass D:

   - relative RMSE hybrid vs FDM, pure WoS vs FDM, and the ratio, for walks/bucket `{64, 256, 1024}` at `4×4`
   - same three numbers for tiles `{4, 8, 16}` at 256 walks/bucket, fixed `k = 2`
   - mean steps: Pass A, Pass C, pure WoS
   - `|I − Q|` size (`N`) and `min_pivot`
   - mean `|∂n u| / range(u)` on the bitten circle, the box, and the rounded box (finite difference, same idea as `hybrid-check` / `helmholtz-check`)
   - GPU vs CPU histogram and Pass C RMSE (week-3 gates, now on `make_example_scene`)

   Exit 0 only if GPU vs CPU ≤ `1e-2` **and** the 1.5× ratio holds at 256 walks/bucket, `4×4`, Pass C / pure WoS walks per pixel equal (32² field is enough for the number; 1080p is for ms, not for RMSE).

8. **`hybrid-check`.** Keep the week-3 `circle_box_scene` path so the old gate still runs. Add `--scene example` for `make_example_scene`. After the shared operator lands, the empty-fallback line must disappear.

Exit: `ctest` passes, `./build/hybrid-check` still passes, `./build/ablation-check` prints a ratio ≥ 1.5.

---

## GPU core

1. **Co-edge SSBO.** Upload `interface_slot` on every edge. Obstacle Pass A still dispatches `histogram_slot` rows only. Dest index written to the histogram is `interface_slot` of the hit edge (range `N`, not `S_obs`). Histogram buffer is `N * (N + 1)` `ivec2` bins, same `1e6` scale.
2. **Empty-tile dispatch.** Second Pass A submit: 4 source sides × `walks_per_bucket` walks on the representative empty tile (SDF node count 0, tile min/max = `(0,0)`…`(dx,dy)`). Read back the 4×4 `Q_empty`. CPU stamps it. Do not put empty walks in the obstacle histogram.
3. **Dirty Pass A.** Compact co-edge buffer of dirty `histogram_slot`s. Zero those rows, dispatch only them, leave other unique rows and `Q_empty` in host memory. Window WASD uses this path.
4. **Pass B glue.** After full or local Pass A, stamp empty rows, `solve_pass_b`, upload `InterfaceValues` of length `N`. `[` `]` skips Pass A, rescales the last `b`, solves, uploads. Print `passes=...` so the report can quote it.
5. **`pass_c.comp`.** Drop `touches_obstacle[]` as a walk-mode switch. Every pixel caps on the tile. Bind interface values by `interface_slot`. Keep a `uint skip_tiles` for the pure-WoS comparison path only (`ablation-check` / `--pure-wos`), not the window.
6. **Present.** Default scene is `make_example_scene`. Phase-only frames do not record Pass A/B/C. Resize still re-runs Pass C. Optional `--res 1080` (or a 1080×1080 window) and `--walks-c 4` for the timing run.
7. **Error graph.** `pass_d.frag` reads `ErrorPlot` (binding 1, `vec4` per bucket: `walks, rmse_h, rmse_w, _`). If `count == 0`, full-frame height as week 3. Else shade the bottom strip as two bar series (hybrid, pure WoS). CPU fills the buffer from `ablation.csv` at startup when the file exists; otherwise leave count 0.
8. **Timestamps.** Same `GpuSubmitTimer` labels. Record **before** (week-3 empty fallback, circle+box, current 720² / 1 walk) and **after** (`make_example_scene`, shared operator, 1080p / 4 walks, plus a 720² / 1 walk row so Pass C’s drop from shorter empty-tile walks is visible). If MoltenVK rejects queries, fence + `cpu-queue` as week 3.

Exit: `./build/helmholtz-wods` shows height around the bitten circle, the box, and the rounded box; `[` / `]` does not print a Pass A time; WASD prints a dirty slot count **<** total unique slots; the error strip appears after `ablation-check`.

---

## Joint gate (end of week)

Run on the M5, Release build, MoltenVK ICD set:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/laplace-check
./build/helmholtz-check
./build/hybrid-check
./build/ablation-check
VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ./build/helmholtz-wods
VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json ./build/helmholtz-wods --res 1080 --walks-c 4
```

| Check | Gate |
|---|---|
| Histogram, GPU vs CPU, `make_example_scene`, same seed | relative RMSE ≤ `1e-2` |
| Pass C field, GPU vs CPU, water cells | relative RMSE ≤ `1e-2` |
| Week-3 `hybrid-check` on `circle_box_scene` | still ≤ `1e-2` |
| Laplace week-2 gate | still ≤ 1% of `u = 1 − x` |
| Empty tank, shared operator, `k = 0` | Pass C within 1% of `1 − x` (no fallback) |
| Obstacles | bitten circle + box + rounded box; height around all three |
| Dirichlet `[` `]` | log shows `passes=B,C` only |
| Move WASD | dirty unique slots < all unique slots; `Q_empty` not rebuilt |
| RMSE ratio hybrid vs pure WoS, 256 walks/bucket, `4×4`, equal walks/pixel | ≥ 1.5 |
| Window | phase animates with A/B idle; error strip if `ablation.csv` present |
| ms | before/after table filled from that run |

Milliseconds (write the measured values; leave blank until the run):

| Pass | How | Before (W3, 720², 1 walk/px) | After (example scene, 1080p, 4 walks/px) | After (example scene, 720², 1 walk/px) |
|---|---|---|---|---|
| A unique | timestamp, else fence | 0.435 | 0.174 | 1.303 |
| A empty | timestamp, else fence | — | 0.036 | 0.131 |
| B | fence around the CPU solve | 0.007 | 0.009 | 0.011 |
| C | timestamp, else fence | 39.517 | 98.786 | 21.578 |
| D | timestamp, else fence | 0.144 | 0.498 | 0.385 |

1080 pass C is a 1080² field, 4 walks/pixel. Pass D in that column presents the 1080×840 window the display clamped. The 720 column is a 720² field, 1 walk/pixel. Same machine, final binary, one run each.

Ablation RMSE (write measured values; leave blank until `ablation-check`):

| walks/bucket | tiles | hybrid vs FDM | pure WoS vs FDM | ratio |
|---|---|---|---|---|
| 64 | 4×4 | 0.08586 | 0.19477 | 2.27 |
| 256 | 4×4 | 0.08306 | 0.19477 | 2.35 |
| 1024 | 4×4 | 0.07664 | 0.19477 | 2.54 |
| 256 | 8×8 | 0.06073 | 0.19477 | 3.21 |
| 256 | 16×16 | 0.07405 | 0.19477 | 2.63 |

`./build/ablation-check`, Release, `make_example_scene`, field 32², 32 walks/pixel for both Pass C and pure WoS, seed 1. The 256 / 4×4 ratio is 2.345× against the 1.5× gate. Pure WoS is one field, so its RMSE is the same on every row.

If the histogram gate fails, fix dest slots (`interface_slot` vs `histogram_slot`) and `Q_empty` stamping before spending time on the error overlay or 1080p.

---

## Suggested order

1. Freeze the contract. Point the window and `ablation-check` at `make_example_scene`. Add `interface_slot` and `α` on `dirichlet_on_boundary` with tests. Keep Pass C fallback until step 4 so the window still runs.
2. CPU `Q_empty` + stamp + Pass A dest fix. Empty-tank `k = 0` through Pass B/C without the fallback.
3. GPU obstacle Pass A writes `interface_slot` dests; GPU empty-tile 4-side dispatch; CPU stamp; Pass B length `N`. This is the blocking checkpoint (`ablation-check` histogram RMSE).
4. Delete Pass C empty fallback on CPU and in `pass_c.comp`. Agreement on `make_example_scene`.
5. Dirty Pass A + WASD / `[` `]` in the window. Print `passes=...`.
6. `ablation-check` vs FDM and vs GPU pure WoS (`skip_tiles`). Fill the RMSE table. Wire `ErrorPlot` in Pass D.
7. 1080p / 4 walks timing run. Fill the ms before/after table. Pass C is the expected bottleneck; shorter empty-tile walks should drop the 720² / 1-walk row versus week 3.

CPU can stamp a CPU-estimated `Q_empty` while GPU empty dispatch is in progress. GPU can keep the week-3 circle+box window behind a `--scene circle-box` flag until step 4.

---

## Plan B (only if the gate blocks)

- Non-convex star steps miss the bitten circle: shrink the step to `domain_distance`, resample direction. Do not drop the difference node and ship three convex bodies.
- `|J₀|` blows up at `16×16` or `k = 2`: shrink `radius_cap` first, then `k`, re-measure. Do not drop Helmholtz weights.
- `I − Q` singular after stamping empty rows: empty-tank `k = 0` first (`u = 1 − x`), then re-enable obstacles. If still singular, drop to `4×4` for the 1.5× gate and record `8`/`16` as unstable.
- 1.5× fails at 256 walks/bucket: raise Pass C / pure WoS walks per pixel together (still equal), then try 1024 walks/bucket. Do not compare hybrid-at-1024 to pure-WoS-at-64.
- Histogram too big at `16×16`: unique rows stay obstacle-only; only the CPU `N × N` matrix grows. If GPU bins for `N × (N+1)` fail, keep GPU histogram as unique-dest plus a separate empty dest list, stamp on CPU.
- Storage image / timestamps: same Plan B as week 3 (SSBO field, fence, `cpu-queue`).
- RenderDoc: still no MoltenVK capture on this Mac. Bottleneck evidence is the ms table, not a `.rdc`.
