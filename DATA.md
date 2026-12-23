# ActiveGeo-858 data format

ActiveGeo-858 evaluates zero-shot cross-view localization. The test split contains 858 satellite images and 46,332 UAV images. There are two annotated targets per scene. An annotation defines the first view of an episode. A view without annotations remains available for acquisition.

## Directory layout

```text
ActiveGeo-858/
  ActiveGeo-858.jsonl
  ActiveGeo-858.npy
  images/
    0000/
      0000.jpg
      image-01.jpeg
      ...
      image-54.jpeg
    ...
```

All image paths are relative to the manifest directory. Keep the image tree referenced in the manifest. The release includes the same annotations in `ActiveGeo-858.jsonl` and `ActiveGeo-858.npy`. The loader reads JSONL first and uses NPY when JSONL is absent. To export JSONL from a trusted NPY, run these commands before creating the JSONL file.

```bash
python -m activemopt audit --dataset activegeo --root "$DATA_ROOT" --export "$DATA_ROOT/ActiveGeo-858.jsonl"
python -m activemopt audit --dataset activegeo --root "$DATA_ROOT"
```

The export checks metadata and image paths and preserves annotation order. NumPy object arrays require pickle and must come from trusted sources. The audit checks file existence.

## Schema

Each UTF-8 line describes one UAV image and its satellite reference. These illustrative rows show an unprompted candidate and an initial observation.

```json
{"satellite_image_path":"images/0000/0000.jpg","drone_image_path":"images/0000/image-01.jpeg","annotations":[]}
{"satellite_image_path":"images/0000/0000.jpg","drone_image_path":"images/0000/image-02.jpeg","annotations":[{"drone_point":[0.5,0.4],"drone_box":[0.5,0.4,0.2,0.3],"satellite_box":[0.6,0.7,0.1,0.2],"drone_sentence":""}]}
```

- Group rows by satellite path. The numeric filename suffix minus one is the global view ID. Never renumber missing views.
- Points use normalized x and y. Boxes use normalized center x, center y, width and height. The target box belongs to the satellite image. The other annotations refer only to the initial UAV image.
- Images are resized with bicubic interpolation, centered on a 512 × 512 gray canvas and normalized using the ImageNet channel statistics. The loader passes the supplied normalized annotations through unchanged.
- The stable episode key is the zero-based row index followed by the zero-based annotation index, separated by a colon. Preserve row order between conversions.
- Only the first observation and acquired images enter the localizer. The policy receives the available IDs and the observation history. Ground truth is used for final scoring only.
- Evaluate P, B and PB separately. End an episode when the policy selects STOP, seven observations have been used, or no unseen candidates remain. Report mean final IoU, fractions reaching 0.25 and 0.50, and mean observations including the first image.

MoP-UAV uses the same fields with train_MoP and test_MoP manifests. Multiple annotations in a single row are independent targets. The language prompt comes from drone_sentence. Data loading preserves the subset of available view IDs in each scene.
