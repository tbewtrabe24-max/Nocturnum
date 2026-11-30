# Git Dataset Cleanup Notes

Date: 2026-10-12

## What Was Done

The dataset folders were removed from the Git index with `git rm -r --cached` and left on disk. The working dataset files were not deleted, moved, or renamed.

The following folders are now ignored by `.gitignore`:

- `CS-Go.v1i.yolov8/`
- `Valorant object detection image dataset/`
- `csgo_competitive_dataset/`
- `Valorant_data/`
- `dataset_aim_expert/`
- `dataset_metadata/`

Generated folders and large artifact patterns are also ignored:

- `data/`, `frames/`, `features/`, `models/`, `runs/`
- `*.mp4`, `*.hdf5`, `*.h5`, `*.npy`, `*.tar`, `*.zip`
- `__pycache__/`, `.venv/`, `.ipynb_checkpoints/`

## Git Size Before and After

Before untracking:

- `git count-objects -vH`: `size: 8.48 GiB`, `count: 3893`, `size-garbage: 4.35 MiB`
- `.git` measured by PowerShell: `9,113,618,578` bytes

After untracking, before any history rewrite:

- `git count-objects -vH`: `size: 8.48 GiB`, `count: 3893`, `size-garbage: 4.35 MiB`
- `.git` measured by PowerShell: `9,112,945,321` bytes

The small byte change is incidental Git metadata/index churn. The approximately 9 GB of historical dataset objects remains in `.git` because this task intentionally did not rewrite Git history.

## Why `.git` Is Still Large

`git rm --cached` stops tracking the datasets from the current commit forward. It does not remove the old dataset blobs from prior commits. Those blobs remain reachable through Git history until history is rewritten and all collaborators/remotes are coordinated.

No history rewrite was performed in this close-out.

## Proposed History Cleanup Plan For User Approval

Only run this after approval, a full backup, and coordination with any remote/collaborators.

1. Create a full filesystem backup of the repository and datasets.
2. Ensure all useful code/docs are committed.
3. Clone or copy the repo to a separate cleanup workspace.
4. Install `git-filter-repo` in that cleanup workspace:

   ```powershell
   pip install git-filter-repo
   ```

5. Run a dry review of tracked paths:

   ```powershell
   git ls-files
   ```

6. Rewrite history to remove dataset paths:

   ```powershell
   git filter-repo --path "CS-Go.v1i.yolov8" --path "Valorant object detection image dataset" --path "csgo_competitive_dataset" --path "Valorant_data" --path "dataset_aim_expert" --path "dataset_metadata" --invert-paths
   ```

7. Verify the cleaned repository:

   ```powershell
   git status
   git count-objects -vH
   git log --stat --oneline --all
   ```

8. Confirm ignored local dataset folders are still available outside Git tracking.
9. If there is a remote, coordinate a force-push window and have every collaborator reclone or hard-reset to the rewritten history. Do not do this silently.

## OneDrive Guidance

The repository currently lives in a OneDrive-like workflow risk zone if datasets and `.git` are synchronized. Large ML datasets and loose Git object stores can cause sync conflicts, partial hydration, slow status checks, and accidental cloud uploads.

Recommended options:

1. Move the Git repository out of OneDrive, for example to `C:\AI Projects\Nocturnum`, and keep datasets in a separate local data directory.
2. If OneDrive must be used, exclude the dataset folders and `.git` from sync using OneDrive selective sync or by keeping the repository outside the OneDrive root.
3. Keep large datasets in an external storage location and reference them through documented local paths or environment variables.
4. Consider DVC, Git LFS, or a manifest-plus-checksum workflow only after deciding the desired storage backend.
