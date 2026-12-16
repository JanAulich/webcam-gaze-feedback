# Provenance

This repository holds the code of the webcam eye-tracking experiment used in the master's thesis.
It contains code only: no participant data, session records, logs, model weights or stimulus videos.

## Tags

- `data-collection`: the code that recorded all study sessions. Its files are those of commit
  `32d9f05` of the original development repository, the commit stored as `provenance.git_commit`
  in every session manifest, with two exceptions: a pilot session label used as an example in a
  comment of `share_results.py`, and a first name used as test data in `run_tests.py`, were
  replaced with neutral examples. The data folder and internal working notes are not included.
- `analysis`: the coding tool and analysis script used to code and analyse the sessions
  (original commit `2d9bab0`). Changed files relative to `data-collection`: `analysis_designA.py`,
  `app.py`, `run_tests.py`, `templates/coder.html`.

## Third-party components

GazeFollower (CC BY-NC-SA) and its model weights are not included; see `requirements.txt`,
`environment.yml` and `models/README.md`.
