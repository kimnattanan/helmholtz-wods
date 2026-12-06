# Week 5 plan — release, report, and demo

Final week from the proposal and `LLM_CONTEXT.md`. Week 4 shipped the hybrid solver. This week packages it as the course deliverables: a clone-and-run README, tag `v1.0`, a 4–6 page report, a one-page GitHub Pages site, a 60–90 s video plus a 30 s phase cut, and a 10-minute demo.

**Must ship**

1. README on `main` such that a clean clone builds with one documented CMake sequence and `./build/helmholtz-wods` shows height around the bitten circle, the box, and the rounded box.
2. Annotated git tag `v1.0` on that commit. No validation **errors** on a `--validate` run. Timestamps in the report come from a run without the validation layer.
3. Technical report, 4–6 pages, ACM `acmart`: method, results, two ablations, one measured failure, limitations, AI-use.
4. Video, 60–90 seconds, plus a 30-second cut that is only the phase-rotating height. GitHub Pages, one screen: hero GIF ≤ 10 s, pipeline, result numbers, before/after milliseconds, limitations, links.
5. Final demo, 10 minutes, then 5 minutes of questions. Both people can explain Walk on Stars, `1/J₀(kr)`, `I − Q`, and the RMSE ratio.
6. Peer evaluation for both members.

**Owners**

| Person                | Core                                                           |
| --------------------- | -------------------------------------------------------------- |
| ณัฐนันท์ จึงธนศิริกูล | README, `--validate`, tag `v1.0`, video, demo machine          |
| รวินท์ โกศล           | Number freeze, report, GitHub Pages, ablation and RMSE answers |

Both rehearse the demo and fill the peer evaluation.

---

## Leave unchanged

The solver stays as week 4 left it. Same `make_example_scene` poses, `k = 2`, `radius_cap = 0.15`, `eps = 1e-4`, `max_steps = 64`, `4×4` default grid, real Dirichlet `α (1 − x/W)`. Pass names stay A/B/C/D. The instance keeps requesting Vulkan 1.2. The report says 1.2.

Still out: 3D, a traveling crest (that needs complex Dirichlet in the solver and in FDM), obstacles that move every frame, ImGui, a Metal port, and a SIGGRAPH submission. The bonus is only a report that can be cut down to a 4-page single-column abstract.

---

## Where week 4 stopped

`./build/helmholtz-wods` already runs Pass A (unique co-edges plus one empty tile), CPU Pass B, tile-capped Pass C, and Pass D. Phase animation does not re-dispatch A or B. Keys: `[` `]` rescale `α` and run B+C, WASD moves the box and re-estimates dirty co-edges, `R` resets. The error strip reads `build/ablation.csv` when that file exists. Present mode prefers `IMMEDIATE` (vsync off).

Week-4 Release numbers already written in `plan-w4.md`, `make_example_scene`, seed 1, field 32², 32 walks/pixel:

| walks/bucket | tiles | hybrid vs FDM | pure WoS vs FDM | ratio |
|---|---|---|---|---|
| 64 | 4×4 | 0.08586 | 0.19477 | 2.27 |
| 256 | 4×4 | 0.08306 | 0.19477 | 2.35 |
| 1024 | 4×4 | 0.07664 | 0.19477 | 2.54 |
| 256 | 8×8 | 0.06073 | 0.19477 | 3.21 |
| 256 | 16×16 | 0.07405 | 0.19477 | 2.63 |

The 256 / 4×4 ratio is the success gate (2.35× against 1.5×). Pure WoS is one field, so its RMSE is the same on every row. At 256 walks/bucket, 16×16 is worse than 8×8. That row is the failure case if the freeze run still shows it.

Milliseconds from the week-4 timing note (M5, final binary):

| Pass | Before (W3, 720², 1 walk/px) | After (example, 1080p, 4 walks/px) | After (example, 720², 1 walk/px) |
|---|---|---|---|
| A unique | 0.435 | 0.174 | 1.303 |
| A empty | — | 0.036 | 0.131 |
| B | 0.007 | 0.009 | 0.011 |
| C | 39.517 | 98.786 | 21.578 |
| D | 0.144 | 0.498 | 0.385 |

The comparable before/after is the 720² / 1 walk column: empty tiles now stop at the tile, and Pass C dropped from 39.5 ms to 21.6 ms. The 1080p column is a larger field and 4 walks/pixel. Quote it as the proposal’s timing point. In the report, keep the two columns separate.

`smoke-w4.md` is a different log (Pass C around 180 ms at 720²). It shows the keys. It is not a timing source.

`ablation-check` also prints mean steps (Pass A / Pass C / pure WoS) and mean `|∂n u| / range(u)` on the three bodies. Those lines are not copied into `plan-w4.md`. The freeze log is their source.

README is still the week-1 page: shader “stubs”, no scene, no keys, no hardware versions. `create_instance` does not enable a validation layer. `ignore_messenger` is compiled and never registered. There is no git tag. Remote is `https://github.com/kimnattanan/helmholtz-wods.git`. `LICENSE` is MIT and names one author.

RenderDoc still has no MoltenVK capture on this Mac. The profile evidence is the millisecond table.

---

## Number freeze (both, before any prose)

One Release run on the M5. Paste the full terminal log into `docs/freeze-w5.txt`. The report, the page, and the video captions copy from that file.

```bash
sw_vers
brew info molten-vk vulkan-loader vulkan-headers glslang glfw | sed -n '1,4p'

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)"
cmake --build build -j
ctest --test-dir build --output-on-failure

export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/laplace-check
./build/helmholtz-check
./build/hybrid-check
./build/hybrid-check --scene example
./build/ablation-check
```

Then the window, Release, validation off:

```bash
./build/helmholtz-wods --frames 3
./build/helmholtz-wods --res 1080 --walks-c 4 --frames 3
```

Record `passes=A,B,C` on startup, then one `[`, one `]`, one WASD key, and `R`. The bracket lines must say `passes=B,C`. WASD must say `passes=A-local` with `dirty` strictly less than `unique`.

If the 256 / 4×4 ratio is still ≥ 1.5, those printed numbers replace `plan-w4.md` in the report. `plan-w4.md` stays as the week-4 record. If the ratio falls under 1.5, stop the write-up and fix the regression. Scene poses, `k`, `radius_cap`, and the equal walk budget stay as week 4.

Every table cell in the report has the command and the date of `docs/freeze-w5.txt` next to it.

---

## README, license, tag

README replaces the week-1 section. A grader should need nothing else.

**Build.** This Mac uses the Unix Makefiles generator, so the build type is `CMAKE_BUILD_TYPE`. `--config Release` alone does not select it. Document:

```bash
brew install molten-vk vulkan-loader vulkan-headers vulkan-validationlayers glslang glfw

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)"
cmake --build build -j
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/helmholtz-wods
```

**Machine.** Apple Silicon M5, the macOS version from `sw_vers`, and the MoltenVK / Vulkan loader / glslang / GLFW versions from the freeze log. Eval hardware is this machine.

**What the binary does.** Default scene `make_example_scene`: bitten circle (circle difference circle), box, rounded box, zero-Neumann, outer Dirichlet `1 − x`. Keys `[` `]` `WASD` `R`. Flags already in `src/main.cpp`: `--res`, `--walks-c`, `--frames`, `--scene example|circle-box`, `--pass-a`, and the new `--validate`.

**Checks.** `ctest`, `laplace-check`, `helmholtz-check`, `hybrid-check` (week-3 circle+box), `hybrid-check --scene example`, `ablation-check`. Say what a pass looks like: Laplace within 1% of `u = 1 − x`, GPU vs CPU relative RMSE ≤ `1e-2`, ablation ratio ≥ 1.5 at 256 walks/bucket and `4×4`.

**Credits.** Cite Jambon et al., *Walk on Decomposed Subdomains*, ACM TOG / SIGGRAPH 2026, doi:10.1145/3811340, and Walk on Stars 2023. Both authors, with the roles in `LLM_CONTEXT.md`. Point at `docs/AI-use-log.md`. State that every SDF is hand-written and every reported number comes from `docs/freeze-w5.txt`.

**Third-party.** A short `THIRD_PARTY_NOTICES.md`: GLFW (Zlib), Vulkan-Headers and Vulkan-Loader (Apache-2.0), MoltenVK (Apache-2.0), glslang (Khronos license). These are Homebrew packages, not vendored. Add both legal names to the MIT copyright line.

**Tag.** After the joint gate below is green, annotated tag `v1.0` on `main`, message includes the freeze ratio at 256 / 4×4. Push `main` and the tag. Bump `VK_MAKE_VERSION(0, 1, 0)` in `create_instance` to `1, 0, 0` in that commit. Leave `apiVersion` at `VK_API_VERSION_1_2`.

---

## Validation

D3 asks for a run with no validation errors. The layer is off today, and the millisecond table must stay a layer-off measurement.

`--validate` on `helmholtz-wods`:

- If `VK_LAYER_KHRONOS_validation` is in the instance layer list, enable it and register the debug-utils messenger.
- Print severity, message id, and text. Return `VK_FALSE` from the callback.
- Enable synchronization validation through the validation-features struct.
- Missing layer: print the layer name and exit non-zero. Install `vulkan-validationlayers` and retry.

Run `./build/helmholtz-wods --validate --frames 3` and save the log next to the freeze file. Errors get fixed before the tag. MoltenVK portability warnings stay in the report limitations, quoted, with the layer still available. The tag notes that the timing run was without `--validate`.

---

## Report

`docs/report/` with `acmart`, option `sigconf,nonacm`, PDF committed. 4–6 pages including references. AI may draft connective prose. The Walk on Stars step, the `1/J₀(kr)` weight, the `I − Q` assembly (including the two-tile empty stamp), and the RMSE definition are rewritten by the team in words each author can say aloud.

Page budget:

| Pages | Section |
|---|---|
| 0.5 | Problem. 2D Helmholtz, SDF obstacles, no volume mesh. What this project keeps from WoDS 2026 (rectangular tiles, linear `I − Q`, one shared empty operator, WoS on zero-Neumann SDF) and what it cuts (3D, city scale, nonzero Neumann, per-frame re-estimation). |
| 1.5 | Method. Pipeline figure: SDF → tiles → Pass A → histogram → Pass B → Pass C → Pass D. Name the GPU resources: SDF SSBO, histogram SSBO, interface SSBO, `RG32F` field. State `interface_slot` vs `histogram_slot`. State the weight `1/J₀(kr)` and the fail at `\|J₀\| < 1e-6`. State Pass D: `height = Re(u · e^{-iφ})`, A/B idle. |
| 0.5 | Protocol. FDM reference, pure WoS with `skip_tiles`, equal walks per pixel, water cells only, seed 1, M5. Ratio is `rmse(pure, FDM) / rmse(hybrid, FDM)`. |
| 1.5 | Results, copied from the freeze log. Laplace gate. GPU vs CPU histogram and Pass C. RMSE table. Mean steps. `\|∂n u\| / range(u)` on the bitten circle, the box, and the rounded box. |
| 1.0 | Ablations: walks/bucket `{64, 256, 1024}` and tile res `{4, 8, 16}` at fixed `k = 2`. Failure: the 16×16 row if it is still worse than 8×8. Describe only a cause the team can defend from the log; otherwise call it an observed non-monotonicity. |
| 0.5 | Performance. The 720² / 1 walk before/after column, then the 1080p / 4 walk timing point. Pass C is the bottleneck. Say which cells are timestamp and which are fence (`pass-b`, and `cpu-queue` if a query was rejected). |
| 0.5 | Limitations and ethics. Real Dirichlet is a standing wave. RenderDoc did not capture MoltenVK here. Validation warnings, if any. AI-use summary with a pointer to `docs/AI-use-log.md`. |

Optional bonus, same sections, `\documentclass[manuscript,nonacm]{acmart}`, held to 4 pages. Same numbers. No new experiments.

---

## GitHub Pages

One static page at `docs/index.html`. Enable Pages on the `main` branch, folder `/docs`. Public URL `https://kimnattanan.github.io/helmholtz-wods/`.

The page shows, in this order:

- Hero GIF ≤ 10 s of the phase motion, and one sentence that uses the freeze ratio at 256 walks/bucket, `4×4`, equal walks/pixel, on the M5.
- Pipeline diagram with Pass A–D and the SSBO each pass reads or writes.
- Results table: quality (the ratio and the hybrid RMSE) and milliseconds, with the hardware line.
- Before/after Pass C at 720² / 1 walk, labeled as the empty-tile change.
- Limitations: standing wave, 16×16 row, Pass C at 1080p / 4 walks, no RenderDoc capture.
- Links: repo, tag `v1.0`, video, 30 s cut, report PDF, the two papers.
- The two roles, one line each.

The GIF is recorded from the same binary as the freeze. Host the video outside the repo (unlisted upload) and link it. Add `*.mov` and `*.mp4` to `.gitignore` if a local cut lands in the tree.

---

## Video

ณัฐนันท์ records the window on the M5. No stock footage. On-screen labels carry the claim so the 30 s cut stands alone.

**60–90 s**

1. Title and the freeze ratio.
2. Height moving around the bitten circle, the box, and the rounded box, with the terminal visible enough to see that phase frames do not print `pass-a`.
3. One `]` press: amplitude changes, log says `passes=B,C`.
4. One WASD press: the box moves, log says `passes=A-local` and a dirty count below the unique count.
5. The error strip, with the spoken line that the bars are hybrid vs pure Walk on Stars at equal walks per pixel.
6. One limitation, spoken: real Dirichlet stands in place, and Pass C dominates the frame.

**30 s cut.** Phase-rotating height only, same scene, labels for the three bodies and the ratio. This is the cut the proposal asks to keep for a poster.

---

## Demo (10 min + 5 min)

Run the tagged binary. Have `docs/freeze-w5.txt` open in case a number is asked. Split the speaking, and either person can take a question.

| Time | Who | What |
|---|---|---|
| 0:00 | both | One sentence: hybrid relative RMSE vs FDM is lower than pure Walk on Stars by the freeze ratio, at equal walks per pixel. |
| 0:30 | รวินท์ | Tank, SDF, zero-Neumann, no mesh. What was cut from the paper. |
| 2:00 | ณัฐนันท์ | Pass A–D on one slide. Where the histogram, `I − Q`, and the field image live. |
| 3:30 | ณัฐนันท์ | Live window. Phase with A/B idle. Point at all three bodies. |
| 5:00 | รวินท์ | `[` `]`, then WASD. Read the `passes=` line. |
| 6:30 | รวินท์ | Error strip tied to the freeze table. Define the ratio in one sentence. |
| 8:00 | ณัฐนันท์ | Millisecond table. 720² before/after, then why the 1080p Pass C cell is larger. |
| 9:00 | รวินท์ | The 16×16 row, the standing wave, and the missing RenderDoc capture. |
| 9:40 | both | Who owns which part. |

Questions either person should answer without notes:

- A Walk on Stars step: star radius, Neumann push of `2 * eps` along the gradient, stop on Dirichlet.
- Why the weight is `1/J₀(kr)`, and what `\|J₀\| < 1e-6` does to that walk.
- What `I − Q` unknowns are (`interface_slot` on every co-edge) and why empty rows come from one 4×4 operator stamped at half weight from each adjacent tile.
- Why `[` `]` skips Pass A (`b` scales with `α`).
- The ratio’s numerator, denominator, grid, and walk budget.
- Why the 1080p Pass C time is not comparable to the week-3 720² time.

---

## Joint gate (tag only after this)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(brew --prefix)"
cmake --build build -j
ctest --test-dir build --output-on-failure
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
./build/laplace-check
./build/helmholtz-check
./build/hybrid-check
./build/hybrid-check --scene example
./build/ablation-check
./build/helmholtz-wods --validate --frames 3
./build/helmholtz-wods --frames 3
```

| Check | Gate |
|---|---|
| `docs/freeze-w5.txt` | contains the five checks, both timing commands, and the key log |
| 256 / 4×4 ratio | ≥ 1.5, and it is the number on the page and in the video |
| `--validate --frames 3` | exits 0, no validation error in the log |
| README | clone path, Release CMake line, ICD, keys, checks, hardware versions |
| Report PDF | 4–6 pages, tables match the freeze file |
| `docs/index.html` | live Pages URL |
| Video | 60–90 s file and a 30 s phase cut, both linked |
| Tag | `v1.0` on the commit that contains the above |
| Demo | one full rehearsal at ≤ 10 minutes |
| Peer evaluation | both submitted |

---

## Suggested order

1. Freeze run. Commit `docs/freeze-w5.txt` only after both people have read the ratio.
2. `--validate`, fix errors, then rewrite the README and `THIRD_PARTY_NOTICES.md`.
3. Report from the freeze tables. Team pass on the four formulas before any other editing.
4. Record the video from the same binary. Cut the GIF and the 30 s clip from that recording.
5. Pages using those assets. Rehearse the demo once with the live window.
6. Tag `v1.0` and push. Fill the peer evaluation the same day.

---

## Plan B

- Validation layer will not load on MoltenVK: commit the install attempt and the loader error. Keep `--validate` in the binary. The report says the layer did not run. Ship the tag only after that sentence is in the PDF.
- A validation error is a real MoltenVK false positive: quote it, leave the layer switch in place, and fix anything that is an actual sync or descriptor bug.
- The 1.5× ratio drops on the freeze run: treat it as a regression against the week-4 table. Repair the walker or the stamp. Scene, `k`, and the equal-budget rule stay fixed.
- Pages is late: `docs/index.html` is still in the tagged commit, and the demo opens that file locally.
- 1080p capture drops frames: record the 720² window. The 30 s cut needs visible phase motion and the three bodies.
- `acmart` is painful locally: Overleaf ACM template, same options, PDF checked back into `docs/report/`.
- Video host is blocked: the 30 s file goes in the course submission even if the page link is temporary.
