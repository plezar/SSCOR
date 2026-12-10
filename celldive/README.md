# Single-image Cell DIVE SSCOR

Create a local run directory outside the fork. Use an OME-TIFF with a calibrated
uint16 YX plane and a same-round DAPI image on the same stitched grid. Open
`notebooks/celldive_review.ipynb` to inspect matched native crops and review pairs.
The preview and sampling commands run without Torch or a GPU.
Training and checkpoint reload use PyTorch 2 or later.

The annotation JSON contains `vertical_x_um`, `horizontal_y_um` and
`out_of_focus_boxes_um`, each initially an empty list. Use µm from the upper-left
corner. Blur boxes use `[x_min, y_min, x_max, y_max]`. The plan JSON accepts
`landmarks` (names mapped to `[x_um,y_um]`), `holdouts` (objects with `label` and
`box_um`), `exclusions_um` (rectangles covering rejected segments), and
`box_roles` (e.g. `{"out_of_focus_boxes_um[0]": "review"}`).

Holdouts can include optional paired `display_limits` in uint16 codes.

Use the preview threshold option to propose DAPI-positive tissue. Inspect the
proposal against both channels and the mosaic footprint. Use `BlockMask.save` to
save the reviewed boolean grid and a separate skipped-field grid with the same
block size. A block covers a native-pixel square clipped at the image border.
Use independent acquisition evidence to confirm skipped fields. For example, a
constant-fill field with rectangular edges in both channels may be identifiable
at level zero. Record how the masks were derived with the pilot artifacts.

From the fork checkout, with all path variables pointing to local files:

```bash
python -m celldive preview --run "$RUN" --source "$CD3E" --dapi "$DAPI" \
  --annotations "$RUN/annotations.json" --plan "$RUN/plan.json" \
  --tissue "$RUN/tissue.npz" --skip "$RUN/skipped.npz"
python -m celldive sample --run "$RUN" --source "$CD3E" \
  --annotations "$RUN/annotations.json" --plan "$RUN/plan.json" \
  --tissue "$RUN/tissue.npz" --skip "$RUN/skipped.npz"
python train.py --dataroot "$RUN/patches" --dataset_mode celldive \
  --checkpoints_dir "$RUN" --name model --gpu_ids 0 --seed 42
python -m celldive restore --run "$RUN" --source "$CD3E" --skip "$RUN/skipped.npz" \
  --checkpoint "$RUN/model/latest_net_G_A.pth" --device cuda:0
python -m celldive review --run "$RUN" --source "$CD3E" \
  --corrected "$RUN/corrected.ome.tif" --plan "$RUN/plan.json"
```

Omit the optional plan and mask arguments for the first preview. After sampling,
set each reviewed training pair's status to `approved` or `rejected` in the
notebook. This mode reads raw uint16 without resizing, and the manifest records
the shared linear intensity mapping. Restoration blends one A-to-B generator
pass using positive weights and directly exports the rounded uint16 prediction.
The skipped mask preserves confirmed pixels at level zero. For a CPU smoke
test, use `--gpu_ids -1` during training and `--device cpu` during restoration.

Run the targeted regression suite with `python -m pytest tests/test_celldive.py`.
