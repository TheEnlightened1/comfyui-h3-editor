"""The registry of golden artifacts: for each file under fixtures/, the function that builds it afresh from
the application as it is now. Tests compare the two. Only capture.py writes.
"""

import ast
import hashlib
import types

from harness import P, REPO_ROOT, deterministic_ids, jsonable, read_json, read_text  # sets sys.path: first

import policy

import compare
import persistence
import scenarios as S

# Floats computed with transcendental functions may differ in the last bit between C libraries.
TOLERANCE = {"policy/conditioning.json": 1e-12}


# --- prompts ----------------------------------------------------------------------------------------

def _from_graph(scenario, render, node="10"):
    return lambda: S.run(scenario)["renders"][render]["graph"][node]["inputs"]["prompt"]


def _direct(build):
    def make():
        with deterministic_ids():
            project = S.new()
            made = build(project)
            return P.clip_prompt(project, made)
    return make


def _single_character(project):
    ana, _, _ = S.people(project)
    return S.clip(project, action="@Ana ties a rope to the post.", cast=[ana["id"]])[0]


def _environment_only(project):
    _, _, harbour = S.people(project)
    return S.clip(project, action="Mist rolls across @Harbour.", cast=[harbour["id"]])[0]


def _two_characters_reordered(project):
    """Picture numbers follow the project's cast order, not the order a clip lists them."""
    ana, ben, harbour = S.people(project)
    return S.clip(project, action="@Ben waves to @Ana in @Harbour.", cast=[harbour["id"], ben["id"], ana["id"]])[0]


def _prompt_only_dialogue(project):
    return S.clip(project, speaker="The old keeper", dialogue="Who goes there?", music="A low cello note.")[0]


PROMPTS = {
    "action_and_camera": _from_graph("prompt_only", "singularity_draft"),
    "prompt_only_dialogue_and_music": _direct(_prompt_only_dialogue),
    "single_character": _direct(_single_character),
    "environment_only": _direct(_environment_only),
    "multiple_characters_and_environment": _from_graph("reference_cast", "singularity_draft"),
    "cast_order_decides_numbering": _direct(_two_characters_reordered),
    "first_and_last_pins": _from_graph("pins_and_mid_guides", "pins_draft"),
    "cast_with_first_pin": _from_graph("pins_and_mid_guides", "cast_first_draft"),
    "dialogue_with_cast_voice": _from_graph("dialogue_and_voice", "pictured_draft"),
    "dialogue_with_unseen_voice": _from_graph("dialogue_and_voice", "unseen_draft"),
    "dialogue_portuguese": _from_graph("dialogue_and_voice", "portuguese_unvoiced_draft"),
    "extension_forward": _from_graph("extend_forward_chain", "singularity_first_draft"),
    "extension_backward": _from_graph("extend_backward", "draft"),
    "extension_with_voice": _from_graph("extend_with_voice_and_pin", "draft"),
    "bridge_short": _from_graph("bridge_short", "draft"),
    "bridge_pin": _from_graph("bridge_pin", "draft"),
    "merge_default_action": _from_graph("merge_join", "draft"),
    "prompt_edit_video_reference": _from_graph("prompt_edit", "draft"),
    "motion_replace": _from_graph("motion_transfer", "replace_preserve_final"),
    "motion_choreography": _from_graph("motion_transfer", "choreography_draft"),
    "motion_rescene_first_pass": _from_graph("motion_transfer", "rescene_realism_fast_final"),
    "motion_rescene_refine_pass": _from_graph("motion_transfer", "rescene_realism_fast_final", "80"),
    "sprite_draft": _from_graph("sprite_draft", "draft"),
    "style_markers": _from_graph("sizes_style_markers_and_refmod", "style_markers_final"),
}


# --- conditioning rules: the pure functions H3 Take calls before it touches a latent -----------------

def conditioning():
    still = types.SimpleNamespace(shape=(1,))
    long = P.linked_length({"mode": "extend_after", "hold": 39}, 4.25)
    short = P.linked_length({"mode": "bridge", "hold": 39, "arrive": "short", "end_hold": 22}, 6.375)
    forward = policy.video_span("extend_after", 39, long, hold_frames=39)
    backward = policy.video_span("extend_before", 39, long, hold_frames=39)
    both = policy.video_span("extend_both", 39, 141, hold_frames=39, align="video")

    def curve(length, span, noise, other=None):
        total = policy.video_steps(length)
        made = policy.hold_curve(total, policy.frame_to_step(span["insert"]), policy.video_steps(span["hold"]),
                                 base=span["keep"], context_noise=noise)
        if other:
            made = policy.merge_curves(made, curve(length, other, noise))
        return made

    def sound(length, span, seconds, feather=8):
        window = policy.audio_window("span", span, length, seconds)
        return {"window": window, "curve": policy.hold_curve(policy.audio_ticks(length), window["first"],
                                                             window["ticks"], feather=feather)}

    arrive = policy.bridge_spans(39, 22, short, hold_frames=39, end_hold_frames=22)
    full = policy.bridge_spans(39, 39, 192, hold_frames=39)
    return jsonable({
        "constants": {
            "policy": {name: getattr(policy, name) for name in
                       ("FPS", "AUDIO_HZ", "MAX_PICTURES", "MAX_REF_VIDEOS", "MAX_REF_AUDIOS", "STRENGTHS")},
            "project": {name: getattr(P, name) for name in
                        ("HOLD", "HANDOVER", "END_HOLD", "JOINT", "MERGE_FRAMES", "BRIDGE_SECONDS", "CONTEXT_NOISE",
                         "LINKED_REALISM", "LONG_TAKE", "REFINE_WINDOW", "REFINE_TAIL", "QUALITIES")},
        },
        "lengths": {
            "shot": {str(s): P.snap_frames(s) for s in (1, 2.5, 4.25, 5, 6.375, 10, 12)},
            "linked": {"%s %s" % (label, s): P.linked_length(link, s)
                       for label, link in (("extend", {"mode": "extend_after", "hold": 39}),
                                           ("bridge_short", {"mode": "bridge", "hold": 39, "end_hold": 22}),
                                           ("bridge_hold", {"mode": "bridge", "hold": 39}),
                                           ("bridge_pin", {"mode": "bridge", "hold": 39, "arrive": "pin"}))
                       for s in (1, 2.625, 4.25, 6.375, 10)},
        },
        "forward": {"span": forward, "curve_with_context_noise": curve(long, forward, P.CONTEXT_NOISE),
                    "curve_frozen": curve(long, forward, 0.0), "sound": sound(long, forward, 39 / 24)},
        "backward": {"span": backward, "curve_with_context_noise": curve(long, backward, P.CONTEXT_NOISE),
                     "sound": sound(long, backward, 39 / 24)},
        "two_sided_hold": {"span": both, "curve_with_context_noise": curve(141, both, P.CONTEXT_NOISE)},
        "bridge_short": {"length": short, "spans": arrive,
                         "curve_with_context_noise": curve(short, arrive[0], P.CONTEXT_NOISE, arrive[1])},
        "bridge_hold": {"spans": full, "curve_with_context_noise": curve(192, full[0], P.CONTEXT_NOISE, full[1])},
        "labels": {
            "pictures_videos_audio": policy.plan("both", start=still, end=still, soft=[still, still], length=124,
                                                 ref_videos=[True, False], ref_audios=1)["labels"],
            "silent_videos_then_voice": policy.plan("none", soft=[still], length=124,
                                                    ref_videos=[False, False, False], ref_audios=1)["labels"],
        },
    })


# --- profiles ---------------------------------------------------------------------------------------

def profiles():
    base_files = {"minimax_h3_ref2va_pruned_int8_convrot.safetensors"}
    sets = {
        "unknown": None,
        "nothing": set(),
        "base_only": base_files,
        "base_and_turbo_lora": base_files | {"minimax_h3_turbo_v4_step600_ema.safetensors"},
        "base_and_pi_lora": base_files | {"minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors"},
        "base_and_pika_flex_lora": base_files | {"pika_h3_flex_ref2va_v1_bf16.safetensors"},
        "singularity_only": {"Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors"},
        "everything": set(S.AVAILABLE),
    }
    status = {row["id"]: row for row in P.profile_status(S.AVAILABLE)}
    return jsonable({
        "default": P.DEFAULT_PROFILE,
        "first_ids_in_menu_order": list(P.PROFILES)[:len(S.BASELINE_PROFILES)],
        "profiles": {name: P.PROFILES[name] for name in S.BASELINE_PROFILES},
        "status": {name: status[name] for name in S.BASELINE_PROFILES},
        "installed_default": {label: P.installed_profile(files) for label, files in sets.items()},
        "custom_on_each_base": {name: P.custom_profile({"id": "m_x", "unet": "own.safetensors", "base": name,
                                                        "steps": {"draft": 5, "final": 9}})
                                for name in S.BASELINE_PROFILES},
        "models": P.MODELS,
        "model_choices": P.MODEL_CHOICES,
    })


# --- protected source -------------------------------------------------------------------------------

# Continuity machinery that no authorised feature changes. None means the whole file.
PROTECTED = {
    "policy.py": ("resolve_keep", "video_steps", "frame_to_step", "audio_ticks", "snap_hold", "video_span",
                  "bridge_spans", "merge_curves", "hold_curve", "audio_window", "plan"),
    "holds.py": None,
    "latent_writer.py": None,
    "nodes.py": ("H3Take", "H3LoadClip", "H3SaveHold", "H3LoadTake", "H3RefineLatent"),
    "project.py": ("linked_length", "end_hold", "arrives_on_pin", "source_range", "load_node", "add_refine",
                   "add_refine_windows", "start_from_take", "linked_range", "side_of", "side_cut", "side_changed",
                   "is_stale", "refresh_link", "join_side"),
}


def _significant(lines):
    """Source lines without blank lines and whole-line comments, so only the code itself is fingerprinted."""
    return "\n".join(line.rstrip() for line in lines if line.strip() and not line.strip().startswith("#"))


def protected_source():
    out = {}
    for name, symbols in PROTECTED.items():
        text = (REPO_ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        lines = text.split("\n")
        if symbols is None:
            out[name] = hashlib.sha256(_significant(lines).encode()).hexdigest()
            continue
        found = {node.name: node for node in ast.parse(text).body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        for symbol in symbols:
            node = found.get(symbol)
            if node is None:
                out["%s::%s" % (name, symbol)] = "missing"
                continue
            first = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            out["%s::%s" % (name, symbol)] = hashlib.sha256(
                _significant(lines[first:node.end_lineno]).encode()).hexdigest()
    return out


# --- the registry -----------------------------------------------------------------------------------

def artifacts():
    """Relative fixture path -> builder, in the order capture writes them. The stored project and archive come
    first because other artifacts are built from the stored copies."""
    out = {persistence.PROJECT_FIXTURE: persistence.baseline_project}
    for name in S.SCENARIOS:
        out["graphs/%s.json" % name] = lambda name=name: S.run(name)
    for name, build in PROMPTS.items():
        out["prompts/%s.txt" % name] = build
    out.update({
        "policy/conditioning.json": conditioning,
        "profiles/builtin_profiles.json": profiles,
        "protected/source_fingerprints.json": protected_source,
        "projects/rerender_stored_project.json": persistence.rerender_stored,
        "projects/describe_stored_project.json": persistence.describe_stored,
        "archives/levels.json": persistence.archive_levels,
        "archives/opened.json": persistence.archive_opened,
        "submission/queued.json": persistence.submitted,
    })
    return out


def check(relative):
    """The differences between a golden artifact and what the application produces now."""
    build = artifacts()[relative]
    if relative.endswith(".txt"):
        return compare.diff_text(read_text(relative), build() + "\n", relative)
    return compare.diff(read_json(relative), jsonable(build()), relative, TOLERANCE.get(relative))
