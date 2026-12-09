# Regression harness

Compares what the application does now with what the unmodified baseline did: H3 Editor 0.18.1, commit
`171ded843bb2a0fa56d89707c7a6d3a109cd69c2`. CPU only: no ComfyUI, torch, model files or GPU.

It checks the graphs, prompts and stored data the editor produces. It cannot check anything ComfyUI or the model
does with them.

## Set up (once)

    python -m venv <somewhere outside the repository>
    <venv>/python -m pip install -r tests/regression/requirements.txt

Python 3.12 is what the baseline was captured with. Node 18 or newer is needed for the frontend tests.

## Run

    <venv>/python tests/regression/run_all.py                      all three suites: do this before every commit
    <venv>/python -m unittest discover -s tests/regression -v      only this harness
    <venv>/python tests/regression/compare.py [--json out.json]    the differences, readable and as JSON

## Contents

| File | What it holds |
|---|---|
| `scenarios.py` | Synthetic projects built with the application's own functions, and the renders taken from them |
| `golden.py` | Every golden artifact and how to build it afresh |
| `persistence.py` | Stored project, archives, the server's open route and what it submits to ComfyUI |
| `harness.py` | Deterministic ids; the real `editor_api.py` with ComfyUI stubbed |
| `compare.py` | Type-strict comparison |
| `test_golden.py` | One test per artifact |
| `test_invariants.py` | Continuity, numbering, guidance and persistence rules written out |
| `test_negative_control.py` | Proof that deliberate differences are caught, and that capture refuses by default |
| `test_fixtures.py` | Fixtures complete, unedited, captured from the baseline |
| `capture.py` | The only writer of fixtures |
| `test_reference_video_acceptance.py` | Phase 2's acceptance tests for independent reference videos, run since Phase 3 |
| `test_reference_videos.py` | Narrow tests of reference videos: prompt, numbering, other renders, takes, archives, refusals |
| `reference_videos.test.mjs` | The editor's reference video logic, run by `run_all.py` with the frontend tests |
| `test_pika_flex_acceptance.py` | Phase 2's acceptance tests for the Pika Flex profile, run since it was implemented |
| `test_pika_flex.py` | Narrow tests of Pika Flex: other renders, reference videos on it, custom checkpoints, the LoRA loaded twice |
| `pika_flex.test.mjs` | What the Models dialog says about a family on its own sigmas, run with the frontend tests |
| `test_render_time.py` | Render time: read from ComfyUI's history, kept on the take, carried by saves and archives |
| `render_time.test.mjs` | How the editor words a render time, run with the frontend tests |
| `test_camera_check.py` | The camera check on takes: moves read from synthetic pictures, what a camera line asks, the route |
| `camera.test.mjs` | The camera picker's sentences and a take's camera rows, run with the frontend tests |
| `camera_sentences.json` | Every move the picker writes, with what the check takes each to ask |
| `test_reference_size_and_mentions.py` | Reference size (project, clip, both passes, the take's record) and the @Names a shot cannot place, built as real prompts |
| `reference_size_and_mentions.test.mjs` | The editor's warning for an @Name the shot cannot place, run with the frontend tests |
| `mention_cases.json` | The mention cases both of those run |
| `test_prism_hyperflow.py` | The PRISM + HyperFlow finish profile: what a final adds to PRISM's graph (four nodes and one input), a finished draft, linked clips, the fallbacks, and that no other profile changes |

## What is normalised

| What | How | Why |
|---|---|---|
| Ids (`project.new_id`) | A counter replaces uuid4 | Random. The only random source: all seeds are explicit |
| Archive manifest `made` | Left out | The clock |
| Dict key order | Not compared | ComfyUI addresses nodes and inputs by name |
| Tuples | Read back as JSON lists | Fixtures are JSON |
| Line endings of text fixtures | LF | Windows checkouts |
| Floats in `policy/conditioning.json` only | Absolute tolerance 1e-12 | `math.cos` can differ in the last bit between C libraries |

Nothing else. Node ids, wiring, file names, numbers, types and every character of every prompt are compared.

## Regenerating goldens

A golden is the baseline. A failing golden means behaviour changed: first decide whether that was intended.

`capture.py` writes only with `--write --reason "..."`, and refuses while any file outside `tests/regression`
differs from the baseline commit. For an intended, reviewed change of behaviour:

1. Run `compare.py --json` and read every difference. Each must be explained by the change.
2. Get the owner's approval for those differences.
3. `capture.py --write --allow-modified-source --reason "..."`
4. Add that exact reason to `APPROVED_CAPTURES_FROM_MODIFIED_SOURCE` in `test_fixtures.py`.
5. Commit fixtures, `MANIFEST.json`, `REGENERATION_LOG.md` and the approval together, apart from the feature code.

Prefer extending the baseline (new scenarios, captured from unmodified source) over replacing it.

Adding a scenario: add it to `scenarios.py` while the application source equals the baseline (a checkout of
this branch), capture, and check that only the new file changed in `MANIFEST.json`.

## Upstream updates

Merging a newer upstream release will, correctly, make goldens differ. Review them as above; the baseline
commit in `harness.py` then moves deliberately, in its own commit.
