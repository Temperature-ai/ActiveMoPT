# Initialization checkpoint

Download `init.pth` from [Google Drive (placeholder)](https://drive.google.com/drive/folders/REPLACE_WITH_RELEASE_FOLDER_ID). Replace the release folder ID before publishing. This checkpoint initializes multi-view adaptation; the adapted localizer and SFT/GRPO policies are produced by training.

Keep `init.pth` and the release `SHA256SUMS.txt` together and verify the file:

```bash
sha256sum -c --ignore-missing SHA256SUMS.txt
```

Set `MOPT=/path/to/init.pth` when launching training. If the file is placed in `checkpoints/init.pth`, the training script uses it by default. DINOv2-Base and OpenAI CLIP ViT-L/14 require their own model paths.
