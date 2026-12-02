# Contribution snapshot

Option B of the assignment: `git shortlog -sne`. Taken 2026-12-01 on the release tag;
covers the whole semester, from the first commit (2026-08-31) to the release
(2026-12-01).

## The release, `v1.0-final` (65 commits)

```
$ git shortlog -sne v1.0-final
    23	Johnathan <jr.miller083@gmail.com>
    10	Evan Gruhlkey <gruhlkeyevan@gmail.com>
    10	EvanGruhlkey <gruhlkeyevan@gmail.com>
     6	Allen Basil <allenbazil17@gmail.com>
     4	Benji <lovesohmong@gmail.com>
     4	evangruhlkey <gruhlkeyevan@gmail.com>
     3	alemanb <lovesohmong@gmail.com>
     2	jrMill344 <157541782+jrMill344@users.noreply.github.com>
     2	malcolmtroy <malcolmtroy01@tamu.edu>
     1	Benji <124807767+alemanb@users.noreply.github.com>
```

## All branches (69 commits)

```
$ git shortlog -sne --all
    23	Johnathan <jr.miller083@gmail.com>
    14	EvanGruhlkey <gruhlkeyevan@gmail.com>
    10	Evan Gruhlkey <gruhlkeyevan@gmail.com>
     6	Allen Basil <allenbazil17@gmail.com>
     4	Benji <lovesohmong@gmail.com>
     4	evangruhlkey <gruhlkeyevan@gmail.com>
     3	alemanb <lovesohmong@gmail.com>
     2	jrMill344 <157541782+jrMill344@users.noreply.github.com>
     2	malcolmtroy <malcolmtroy01@tamu.edu>
     1	Benji <124807767+alemanb@users.noreply.github.com>
```

The four commits not in the release are on `origin/user-study` (Evan), a standalone
user-study app that was not merged into `main`.

## Per person

Git lists some people under several names. Combined (all branches):

| Team member | Git identities | Commits | Work, from the commit history |
|---|---|---:|---|
| Evan Gruhlkey | `EvanGruhlkey`, `Evan Gruhlkey`, `evangruhlkey` | 28 | Repository setup, YOLO pose, switch to ONNX models for GPUs, `src/` cleanup and hardware check, pose outputs and tracker labels, Trial 3 normal-work clips, user study (branch `user-study`), most merges |
| Johnathan Miller | `Johnathan`, `jrMill344` | 25 | Backend API, front/back integration and the start script, video upload, shared PostgreSQL database (Supabase), labeling data, cross-validation training pipeline, Trials 1 to 3, YouTube test, validation set and final report |
| Benjamin Aleman | `alemanb`, `Benji` | 8 | Migration to uv, per-person sliding window, temporal classifier (sampler, GRU/TCN model, gate, signal plots), native-resolution inference, final release record |
| Allen Basil | `Allen Basil` | 6 | ByteTrack IDs, live pose tracking, camera selection, removing the head keypoints, confidence on tags |
| Malcolm Troy | `malcolmtroy` | 2 | Dashboard UI, settings popup |

Notes:

- `jrMill344` is counted as Johnathan Miller (a GitHub web-editor identity on the
  first day's README commits).
- Two of Benjamin's eight commits are the release itself: the merge of
  `feature/modelTraining3` into `main` and the commit adding this folder.
- Counts include merge commits. A commit count does not measure the size of the work:
  one commit here ranges from a typo fix to a full training trial.
