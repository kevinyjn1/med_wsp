# Weight viewer

An interactive 3D view of network weights and of our analysis results, in the spirit of
[bbycroft.net/llm](https://bbycroft.net/llm): every matrix is a slab drawn cell by cell from the real
numbers, layers stack into a tower, and attention and MLP groups sit at different depths.

## Run

```bash
python -m wsp.viz_export mit3 mit8 weightdiff exp06 interventions looping exp05c exp04 exp08   # from the repo root: writes viz/public/data/
npm install --prefix viz
npm run dev --prefix viz                   # http://localhost:5173
```

`viz/public/data/` is not in git; the exporter rebuilds it from `external/lm_understand-logs` (MIT's released
networks) and from `experiments/*/processed/`.

## Hosted copy

https://kevinyjn1.github.io/med_wsp/ (GitHub Pages, served from the `gh-pages` branch; add `?d=<dataset id>` to
open one dataset, for example `?d=exp04_medqa_prompts`). To update it after exporting data:

```bash
scripts/deploy_viewer.sh
```

The script builds the site and replaces the `gh-pages` branch with the built files and the exported data (about
40 MB). The build uses relative paths (`base: "./"` in `vite.config.js`), so it works from that sub-folder.

## Datasets

| Id | What it shows |
|---|---|
| `mit3_python`, `mit3_romaji`, `mit3_english` | The four transformer blocks Astra was given in MIT experiment 3 (7,084,032 weights each), with the copying heads marked: named by Astra and confirmed by measurement, named but not confirmed, or measured but missed. |
| `mit8_qwen_p50c` | MIT experiment 8: the two edited MLP output matrices of Qwen3.5-0.8B (before, change, the 64 edited columns, the loop direction). Needs `python experiments/exp_03_mit8_math/apply_edit.py` first. |
| `exp06_edit_run1` | EXP-06: the one MLP unit of Phi-3.5 that Astra edited and then rejected (location, each unit's push on answer A, the unit's output direction before and after), and one cell per practice question: margin before, fixed / broken, change of the margin. Needs the run's `work` folder (local only). |
| `interventions_mediphi_instruct_bare_phi` | EXP-05b: for each of the 32 layers, what happens to Phi-3.5's MedQA answers (bare prompt) when that layer's residual stream, attention output, MLP output, attention weights or MLP weights come from MediPhi-Instruct. Per question set (gain, loss, both): change of the correct answer's margin and share answered correctly. Needs `experiments/exp_05_medical_circuit/processed/patch_mediphi_instruct_bare/`. |
| `exp04_medqa_prompts` | EXP-04: the MedQA baseline. A table of accuracy for Phi-3.5, MediPhi and MediPhi-Instruct under three prompts next to the paper's numbers, with the values printed on the cells; the three prompts verbatim in the sidebar; and one cell per test question showing which model answers it correctly under each prompt, in the same order everywhere. Hovering a question shows its id, the correct letter, each model's pick under each prompt and the start of its text. Needs `experiments/exp_04_medqa_baseline/processed/picks_test.csv` and the `lmeval_chat_*` files (in git). |
| `exp08_clue_plus` | EXP-08: three open CLUE+ tasks (MEDEC, ICD-10 codes, MeQSum). One table per task with the paper's scores above ours, the lead of MediPhi and MediPhi-Instruct over Phi-3.5 next to the paper's, the prompts in the sidebar, and one cell per example for every model in the same order (hover: the example and each model's answer). Needs `experiments/exp_08_clue_plus/processed/summary.json` and the three `*_per_example.csv` files (in git), and the task data (downloaded on first use). |
| `exp05c_transfer_transfer1` | EXP-05c: the transfer of MediPhi-Instruct weights that Astra built and then withdrew. Every transfer it scored (where it took donor weights, change of accuracy and margin per question set and prompt), the candidate's weights against the full donor difference with the 256 MLP units taken per layer, and one cell per question for Astra's three practice sets and the test split (margin before, fixed / broken, change of the margin, and the donor itself for comparison). Needs `experiments/exp_05_medical_circuit/processed/check_transfer1.json`, `check_transfer1_questions.jsonl` and `check_transfer1_test_questions.jsonl` (in git). |
| `looping_phi_dev_600` | EXP-07: change of accuracy, change of the margin and number of changed answers when a 4-layer window of Phi-3.5 is run twice (damped rule and plain repetition), by window position. |
| `weightdiff_mediphi_phi` | Relative size of MediPhi minus Phi-3.5, per attention head (Q, K, V, O) and per MLP neuron (gate, up, down), for all 32 layers. |

## Controls

Drag to pan, right-drag to rotate, scroll to zoom at the cursor, click a matrix to frame it, `R` to reset.
Hovering a cell shows its row, column, head and value. The contrast slider changes the exponent applied to
the color scale.

## Data format

`data/<id>/manifest.json` lists layers -> groups -> panels. A panel is one matrix stored row-major in
`<panel>.bin`, either `float32` or one byte per cell holding `sign(x) * sqrt(|x| / vmax)` (fine steps near
zero, no clipping). `colorMax` is where the color scale saturates. Signed values use a blue / gray / red
diverging scale; magnitudes use a one-hue blue scale. A `float32` panel may declare `missing`: cells holding that
value were not measured and are drawn hatched (`missingText` replaces the hover text "not measured", for example
for the empty tail of a grid that is larger than its list). Column labels thin out like axis ticks when the
camera is far away, so they never overlap. Further optional fields: `colorMin` on a magnitude panel (the value
drawn in the darkest color, for values far from zero); `cellLabels` on a panel (a text printed on each cell, shown
while the cell is large enough; a text of several lines, separated by `<br>`, shows its first line only while the
cell is too low for all of them); `cellNotes` on a panel, naming a list in the manifest's top-level `cellNotes`
(one text per cell, shown on hover with its line breaks); and a top-level `texts` (`title` plus `blocks` of
`label` and `text`) for verbatim texts such as prompts, shown in the sidebar. `rowNames` names a panel's rows in the hover readout when the row
labels are drawn once, next to the first panel of the row; clicking such a panel frames the whole row. Marks carry a status (`good`, `warning`, `serious`)
that is always shown with an icon and a text label, never by color alone.
