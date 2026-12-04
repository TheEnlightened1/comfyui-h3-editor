"""The golden generation scenarios. Every project here is built with the application's own functions
(add_clip, add_cast, add_linked, plan_render, finish_render, ...) and every graph is what plan_render returned.

All names, text and files are synthetic. No file on disk is read: graphs only name assets.
"""

import copy

from harness import P, deterministic_ids, jsonable

PROFILES = P.PROFILES

SEED = 1234567
FOLDER = "golden"
ASSETS = "h3take_projects/golden/assets"
CLIPS = "h3take_projects/golden/clips"

HYPERFLOW_FILES = (
    "hyperflow/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors",
    "hyperflow/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors",
)
# What "ComfyUI lists" in these scenarios. Frozen on purpose: it is an input, so it must not follow the code.
AVAILABLE = frozenset(HYPERFLOW_FILES) | frozenset((
    # diffusion models
    "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors",
    "dasiwa_minimax_h3_ref2va_v4_pruned_int8.safetensors",
    "dasiwa_minimax_h3_ref2va_v4_pruned_turbo_int8.safetensors",
    "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_int8_row-wise_convrot_runtime_mixed.safetensors",
    "10Eros_Max_h3_8stepTURBO_beta7_fix1-native_int8_protected_edges_HQ.safetensors",
    "PRISM_DMAD_PDMD_int8.safetensors",
    "s3.safetensors",
    "s3_10ErosMax_SingularityV2_TriPRISM_turbofusion8s_realism15_int8_convrot.safetensors",
    "golden/singularity_v13_synthetic.safetensors",
    "golden/custom_synthetic.safetensors",
    "rt_detr_v4-x-hgnet_fp16.safetensors",
    "relayvsr_x2_lightx2v_int8_convrot.safetensors",
    # LoRAs
    "minimax_h3_turbo_v4_step600_ema.safetensors",
    "minimax_pi_h3_4step_fl2va_pruned_rank_64_fp16.safetensors",
    "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
    "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
    "MMH3-Realism-V2.safetensors",
    "h3_character_swap_v1.5.safetensors",
    "golden/style_a.safetensors",
    "golden/detail_b.safetensors",
    "golden/off_c.safetensors",
    # encoders, VAEs, upscalers
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "minimax_h3_video_vae_fp16.safetensors",
    "minimax_h3_audio_vae_fp32.safetensors",
    "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    "relayvsr_flash_vae_x2_fp32.safetensors",
    # capabilities, as editor_api.available_models names them
    "sam3-nodes",
    "motion-nodes",
    "motion-checkpoints:sam3.1_multiplex_fp16.safetensors",
    "motion-checkpoints:sdpose_wholebody_fp16.safetensors",
    "motion-control:minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
    "refmod:golden_mod",
))
NO_HYPERFLOW = AVAILABLE - frozenset(HYPERFLOW_FILES)

# The built-in profiles of the baseline, in menu order. Later versions may append, never edit or reorder.
BASELINE_PROFILES = ("hyperflow", "h3_turbo", "pi_h3", "lightx2v", "h3", "singularity", "dasiwa", "dasiwa_turbo",
                     "dasiwa_v5", "eros", "prism", "sulphur3", "triprism")

CUSTOM_CHECKPOINTS = [
    {"id": "m_sing13", "title": "Singularity v1.3 (synthetic)", "base": "singularity",
     "unet": "golden/singularity_v13_synthetic.safetensors"},
    {"id": "m_h3tuned", "title": "Tuned H3 (synthetic)", "base": "h3", "unet": "golden/custom_synthetic.safetensors",
     "steps": {"draft": 8, "final": 16}, "sampler": "euler", "scheduler": "beta57"},
    {"id": "m_fixed", "title": "On pi-H3 settings (synthetic)", "base": "pi_h3",
     "unet": "golden/custom_synthetic.safetensors"},
    {"id": "m_nolora", "title": "LightX2V without LoRA (synthetic)", "base": "lightx2v",
     "unet": "golden/custom_synthetic.safetensors", "lora": False},
    {"id": "m_hfbase", "title": "On HyperFlow settings (synthetic)", "base": "hyperflow",
     "unet": "golden/singularity_v13_synthetic.safetensors", "steps": {"final": 8}},
]

ACTION = "@Ana walks beside @Ben along @Harbour and stops at a mooring post."
CAMERA = "A slow tracking shot at chest height."
SOUND = "Gulls and water slapping against stone."


# --- building blocks -------------------------------------------------------------------------------

def asset(name):
    return {"file": name, "subfolder": ASSETS}


def new(profile="singularity", fmt="16:9", **settings):
    project = P.new_project("Golden")
    P.set_project(project, dict({"format": fmt, "profile": profile}, **settings))
    return project


def people(project):
    """Two characters and one place, the way the editor stores an environment: as a cast member."""
    ana = P.add_cast(project, dict(asset("ana_front.png"), name="Ana",
                                   description="a woman in her thirties with short black hair and a green wool coat",
                                   pictures=[asset("ana_side.png")], voice=asset("ana_voice.wav")))
    ben = P.add_cast(project, dict(asset("ben_front.png"), name="Ben",
                                   description="a tall man with a grey beard and a yellow raincoat"))
    harbour = P.add_cast(project, dict(asset("harbour_wide.png"), name="Harbour",
                                       description="a stone fishing harbour at dusk with red mooring posts",
                                       pictures=[asset("harbour_left.png"), asset("harbour_detail.png")]))
    return ana, ben, harbour


def clip(project, **fields):
    base = {"action": "A keeper walks to the window and looks out at the sea.", "camera": CAMERA,
            "sound": SOUND, "seconds": 5}
    base.update(fields)
    made, item = P.add_clip(project, base)
    return made, item


def cast_clip(project, **fields):
    ana, ben, harbour = people(project)
    base = {"action": ACTION, "cast": [ana["id"], ben["id"], harbour["id"]]}
    base.update(fields)
    return clip(project, **base)


def plan(project, clip_id, quality, available=AVAILABLE, seed=SEED, **extra):
    job, graph = P.plan_render(project, FOLDER, clip_id, quality, seed, available, **extra)
    return job, graph


def render(project, clip_id, quality, available=AVAILABLE, seed=SEED, **extra):
    """One render as a record: the graph queued and the job that would become a take."""
    job, graph = plan(project, clip_id, quality, available, seed, **extra)
    return {"graph": graph, "job": job}


def attach(project, job, graph, frames=None):
    """The take a finished render becomes, through the application's own pending and finish steps."""
    job["id"] = "job_" + job["take"]
    P.add_pending(project, job)
    name = "%s_%s_00001_" % (job["clip"], job["take"])
    P.finish_render(project, job["id"], {"filename": name + ".mp4", "subfolder": CLIPS},
                    {"poster": name + ".jpg", "frames": int(frames or graph["10"]["inputs"]["length"])})
    return job["take"]


def take(project, clip_id, quality="draft", available=AVAILABLE):
    job, graph = plan(project, clip_id, quality, available)
    attach(project, job, graph)


def item_of(project, clip_id):
    return next(i for i in project["timeline"] if i["clip"] == clip_id)


def linked(project, made, item):
    """What a linked clip stores, and where it and its sources sit on the timeline."""
    return {"link": copy.deepcopy(made["link"]), "timeline": copy.deepcopy(project["timeline"]),
            "linked_item": item["id"]}


def two_sources(project, **fields):
    """Two rendered clips side by side, the first with the cast."""
    first, first_item = cast_clip(project, **fields)
    second, second_item = clip(project, name="Second", action="Rain starts to fall over the empty quay.")
    take(project, first["id"])
    take(project, second["id"])
    return first, item_of(project, first["id"]), second


def footage(project, frames=120):
    source = {"id": "f1", "file": "footage.mp4", "subfolder": CLIPS, "frames": frames, "quality": "footage",
              "size": [544, 960]}
    made, _ = P.add_footage(project, "Footage", source)
    return made


# --- scenarios -------------------------------------------------------------------------------------

SCENARIOS = {}


def scenario(fn):
    SCENARIOS[fn.__name__] = fn
    return fn


def run(name):
    with deterministic_ids():
        return {"scenario": name, "description": " ".join(SCENARIOS[name].__doc__.split()),
                "renders": jsonable(SCENARIOS[name]())}


@scenario
def prompt_only():
    """Ordinary prompt-only shots: a ref2va-only family, HyperFlow's fl2va file, and the 20-step H3 refine."""
    out = {}
    for profile, qualities in (("singularity", ("draft", "final")), ("hyperflow", ("draft", "final")),
                               ("h3", ("final",))):
        project = new(profile)
        made, _ = clip(project)
        for quality in qualities:
            out["%s_%s" % (profile, quality)] = render(project, made["id"], quality)
    return out


@scenario
def reference_cast():
    """Reference-to-video with two characters and an environment, several pictures each."""
    out = {}
    for profile, qualities in (("singularity", ("draft", "final")), ("hyperflow", ("draft",))):
        project = new(profile)
        made, _ = cast_clip(project)
        for quality in qualities:
            out["%s_%s" % (profile, quality)] = render(project, made["id"], quality)
    return out


@scenario
def dialogue_and_voice():
    """Structured dialogue with a pictured speaker's cast voice, an unseen voice, and another language."""
    out = {}
    project = new()
    made, _ = cast_clip(project, speaker="@Ana", dialogue="We should go before the tide turns.")
    out["pictured_draft"] = render(project, made["id"], "draft")
    out["pictured_final"] = render(project, made["id"], "final")
    project = new()
    narrator = P.add_cast(project, {"name": "Narrator", "description": "an older man with a low gravelly voice",
                                    "voice": asset("narrator.wav")})
    made, _ = clip(project, speaker="@Narrator, off-screen", dialogue="Nobody came back that night.",
                   cast=[narrator["id"]])
    out["unseen_draft"] = render(project, made["id"], "draft")
    project = new(language="Portuguese")
    made, _ = cast_clip(project, speaker="@Ben", dialogue="Vamos embora agora.")
    out["portuguese_unvoiced_draft"] = render(project, made["id"], "draft")
    return out


@scenario
def pins_and_mid_guides():
    """First and last pinned frames with a mid-frame guide, with and without cast."""
    out = {}
    project = new()
    made, _ = clip(project, first=asset("first.png"), last=asset("last.png"),
                   mid_guides=[dict(asset("guide.png"), frame=48)])
    out["pins_draft"] = render(project, made["id"], "draft")
    out["pins_final"] = render(project, made["id"], "final")
    project = new()
    made, _ = cast_clip(project, first=asset("first.png"))
    out["cast_first_draft"] = render(project, made["id"], "draft")
    return out


@scenario
def extend_forward_chain():
    """Forward extension of a cast shot, then an extension of that extension, on a fine-tune and on HyperFlow."""
    out = {}
    for profile in ("singularity", "hyperflow"):
        project = new(profile)
        source, source_item = cast_clip(project)
        take(project, source["id"])
        first, first_item = P.add_linked(project, item_of(project, source["id"])["id"], "extend_after",
                                         seconds=4.25, action="@Ana turns and walks away along the quay.")
        record = linked(project, first, first_item)
        job, graph = plan(project, first["id"], "draft")
        record.update(graph=graph, job=copy.deepcopy(job))
        out[profile + "_first_draft"] = record
        out[profile + "_first_final"] = render(project, first["id"], "final")
        attach(project, job, graph)
        second, second_item = P.add_linked(project, item_of(project, first["id"])["id"], "extend_after",
                                           seconds=4.25, action="@Ana stops and looks back.")
        record = linked(project, second, second_item)
        record.update(render(project, second["id"], "final"))
        out[profile + "_second_final"] = record
    return out


@scenario
def extend_backward():
    """Backward extension: the source's head is held at the end of the new take."""
    project = new()
    source, _ = cast_clip(project)
    take(project, source["id"])
    made, item = P.add_linked(project, item_of(project, source["id"])["id"], "extend_before", seconds=4.25,
                              action="@Ana and @Ben arrive at the quay.")
    record = linked(project, made, item)
    record.update(render(project, made["id"], "draft"))
    return {"draft": record, "final": render(project, made["id"], "final")}


@scenario
def extend_with_voice_and_pin():
    """An extension that speaks with a cast voice and carries a mid-frame guide: references beside held context."""
    project = new()
    source, _ = cast_clip(project)
    take(project, source["id"])
    made, _ = P.add_linked(project, item_of(project, source["id"])["id"], "extend_after", seconds=4.25,
                           action="@Ana speaks to @Ben.")
    P.update_clip(project, made["id"], {"speaker": "@Ana", "dialogue": "It is later than I thought.",
                                        "mid_guides": [dict(asset("guide.png"), frame=90)]})
    return {"draft": render(project, made["id"], "draft"), "final": render(project, made["id"], "final")}


def _bridge(mode, arrive=None):
    project = new()
    first, first_item, _ = two_sources(project)
    made, item = P.add_linked(project, first_item["id"], mode, action="One continuous move across the quay.",
                              arrive=arrive)
    record = linked(project, made, item)
    record.update(render(project, made["id"], "draft"))
    return {"draft": record, "final": render(project, made["id"], "final")}


@scenario
def bridge_short():
    """A bridge that arrives on a short run of the next clip (the default)."""
    return _bridge("bridge")


@scenario
def bridge_pin():
    """A bridge that arrives on the next clip's first frame, pinned."""
    return _bridge("bridge", "pin")


@scenario
def bridge_hold():
    """A bridge that holds a full run of the next clip, with a landing guide."""
    return _bridge("bridge", "hold")


@scenario
def merge_join():
    """Merge: the join between two clips regenerated, both trimmed to keep the scene's length."""
    project = new()
    first, first_item, _ = two_sources(project)
    made, item = P.add_linked(project, first_item["id"], "merge")
    record = linked(project, made, item)
    record.update(render(project, made["id"], "draft"))
    return {"draft": record, "final": render(project, made["id"], "final")}


@scenario
def trimmed_source_joins():
    """Sources trimmed on the timeline: the join snaps to the latent grid, and a later trim is rejoined at render."""
    out = {}
    project = new()
    source, _ = cast_clip(project)
    take(project, source["id"])
    item = item_of(project, source["id"])
    P.update_item(project, item["id"], {"out": 100})
    made, placed = P.add_linked(project, item["id"], "extend_after", seconds=2.5, action="@Ana carries on.")
    record = linked(project, made, placed)
    record.update(render(project, made["id"], "draft"))
    out["trimmed_tail"] = record
    P.update_item(project, item["id"], {"out": 80})
    job_graph = render(project, made["id"], "draft")
    job_graph.update(linked(project, made, placed))
    out["trimmed_again"] = job_graph
    project = new()
    source, _ = cast_clip(project)
    take(project, source["id"])
    item = item_of(project, source["id"])
    P.update_item(project, item["id"], {"in": 10})
    made, placed = P.add_linked(project, item["id"], "extend_before", seconds=2.5, action="@Ana approaches.")
    record = linked(project, made, placed)
    record.update(render(project, made["id"], "draft"))
    out["trimmed_head"] = record
    return out


@scenario
def track_and_extension():
    """A shot generated to a sound track, and an extension that carries the track on."""
    project = new()
    source, _ = cast_clip(project, track=dict(asset("song.wav"), **{"from": 12.5}))
    out = {"source_draft": render(project, source["id"], "draft")}
    take(project, source["id"])
    made, _ = P.add_linked(project, item_of(project, source["id"])["id"], "extend_after", seconds=4.25,
                           action="@Ana keeps singing.")
    out["extension_final"] = render(project, made["id"], "final")
    return out


@scenario
def long_take():
    """A take longer than 10.4 s: its refine pass runs in context windows."""
    project = new()
    made, _ = cast_clip(project, seconds=12)
    return {"draft": render(project, made["id"], "draft"), "final": render(project, made["id"], "final")}


@scenario
def fixed_sigma_profile():
    """pi-H3: its own fixed sigmas and stock LoRA loader, refining on itself without HyperFlow and handing
    finals to HyperFlow when installed."""
    project = new("pi_h3")
    made, _ = clip(project)
    refs, _ = cast_clip(project)
    return {"plain_draft": render(project, made["id"], "draft", NO_HYPERFLOW),
            "plain_final_own": render(project, made["id"], "final", NO_HYPERFLOW),
            "cast_draft": render(project, refs["id"], "draft", NO_HYPERFLOW),
            "cast_final_own": render(project, refs["id"], "final", NO_HYPERFLOW),
            "cast_final_handoff": render(project, refs["id"], "final")}


@scenario
def custom_checkpoints():
    """A project's own checkpoints on several bases: inheritance of steps, sampler, scheduler, sigmas and LoRA."""
    out = {}
    for row in CUSTOM_CHECKPOINTS:
        project = new(checkpoints=copy.deepcopy(CUSTOM_CHECKPOINTS))
        P.set_project(project, {"profile": row["id"]})
        made, _ = cast_clip(project)
        out[row["id"] + "_draft"] = render(project, made["id"], "draft", NO_HYPERFLOW)
        out[row["id"] + "_final"] = render(project, made["id"], "final", NO_HYPERFLOW)
        out[row["id"] + "_profile"] = P.project_profiles(project)[row["id"]]
    return out


PROJECT_LORAS = [
    {"file": "golden/style_a.safetensors", "strength": 0.8},
    {"file": "golden/detail_b.safetensors", "strength": 0.5, "start_sigma": 0.6},
    {"file": "golden/off_c.safetensors", "strength": 1.0, "on": False},
    {"file": "golden/not_installed.safetensors", "strength": 1.0},
]


@scenario
def lora_stacks():
    """Project and clip LoRAs: order, override, off, missing, start_sigma, the family LoRA before them and the
    Realism Slider's strength on ordinary and linked clips."""
    out = {}
    for profile in ("singularity", "lightx2v"):
        project = new(profile, loras=copy.deepcopy(PROJECT_LORAS))
        plain, _ = clip(project)
        own, _ = cast_clip(project, loras=[{"file": "golden/style_a.safetensors", "strength": 0.3},
                                           {"file": "golden/off_c.safetensors", "strength": 0.4}])
        out[profile + "_plain_draft"] = render(project, plain["id"], "draft")
        out[profile + "_plain_final"] = render(project, plain["id"], "final")
        out[profile + "_clip_final"] = render(project, own["id"], "final")
        take(project, own["id"])
        made, _ = P.add_linked(project, item_of(project, own["id"])["id"], "extend_after", seconds=4.25,
                               action="@Ana carries on.")
        out[profile + "_inherited_extension_final"] = render(project, made["id"], "final")
    for value in (0, 2.0):
        project = new(realism=value)
        made, _ = cast_clip(project)
        out["realism_%s_final" % value] = render(project, made["id"], "final")
    return out


@scenario
def few_step_lora_setups():
    """Ways a few-step LoRA can be run with no built-in profile, which later guards must not break: a family LoRA
    also listed on the project, and a 4-step custom checkpoint with the LoRA as a project LoRA. Synthetic: this
    is not anyone's production configuration."""
    out = {}
    family = PROFILES["lightx2v"]["lora"][0]
    project = new("lightx2v", loras=[{"file": family, "strength": 0.5}])
    made, _ = cast_clip(project)
    out["family_lora_listed_again_draft"] = render(project, made["id"], "draft")
    out["family_lora_listed_again_final"] = render(project, made["id"], "final")
    row = {"id": "m_four", "title": "Four steps (synthetic)", "base": "singularity",
           "unet": "golden/singularity_v13_synthetic.safetensors", "steps": {"draft": 4, "final": 4},
           "sampler": "euler", "scheduler": "simple"}
    project = new(checkpoints=[row], loras=[{"file": "golden/style_a.safetensors", "strength": 1.0}])
    P.set_project(project, {"profile": "m_four"})
    made, _ = cast_clip(project)
    out["four_step_draft"] = render(project, made["id"], "draft")
    out["four_step_final"] = render(project, made["id"], "final")
    take(project, made["id"])
    longer, _ = P.add_linked(project, item_of(project, made["id"])["id"], "extend_after", seconds=4.25,
                             action="@Ana carries on.")
    out["four_step_extension_final"] = render(project, longer["id"], "final")
    return out


@scenario
def finish_drafts():
    """Finishing a draft from its saved latents: a whole shot, an extension, and part of a take."""
    has = lambda found: True
    out = {}
    project = new()
    made, _ = cast_clip(project)
    take(project, made["id"])
    out["whole"] = render(project, made["id"], "finish", has_latents=has)
    extension, _ = P.add_linked(project, item_of(project, made["id"])["id"], "extend_after", seconds=4.25,
                                action="@Ana carries on.")
    take(project, extension["id"])
    out["extension"] = render(project, extension["id"], "finish", has_latents=has)
    project = new()
    made, _ = cast_clip(project)
    take(project, made["id"])
    out["part"] = render(project, made["id"], "finish", has_latents=has, part={"in": 17, "out": 68})
    out["part_without_latents"] = render(project, made["id"], "finish", has_latents=lambda found: False,
                                         part={"in": 17, "out": 68})
    return out


@scenario
def prompt_edit():
    """Edit with prompt: the existing use of <Video 1>, on a draft, a final and a finish of the edit draft."""
    edit = {"take": "f1", "in": 20, "out": 96, "prompt": "Make the coat red.", "first": asset("edit_first.png")}
    project = new("hyperflow", "9:16")
    made = footage(project, 124)
    job, graph = plan(project, made["id"], "draft", edit=copy.deepcopy(edit))
    out = {"draft": {"graph": graph, "job": copy.deepcopy(job)},
           "final": render(project, made["id"], "final", edit=copy.deepcopy(edit))}
    attach(project, job, graph, frames=124)
    P.choose_take(project, made["id"], job["take"])
    out["finish_of_edit_draft"] = render(project, made["id"], "finish", has_latents=lambda found: True)
    return out


def _motion(frames, motion, quality, **cast_fields):
    project = new("hyperflow", "9:16")
    source = footage(project, frames)
    hero = P.add_cast(project, dict(asset("rin.png"), name="Rin", description="a dancer", **cast_fields))
    spec = dict(motion)
    if spec.pop("use_cast", False):
        spec["cast"] = hero["id"]
    else:
        spec["character"] = asset("rin.png")
    made, _ = P.add_motion_clip(project, source["id"], first=0, last=frames, motion=spec)
    return render(project, made["id"], quality)


@scenario
def motion_transfer():
    """Motion Transfer: replace (stylised and photoreal), multi-window, choreography and re-scene presets."""
    return {
        "replace_preserve_final": _motion(120, {"mode": "replace", "style": "preserve", "use_cast": True}, "final"),
        "replace_photoreal_final": _motion(120, {"mode": "replace", "style": "photoreal", "plate": False}, "final"),
        "replace_multiwindow_draft": _motion(230, {"mode": "replace", "style": "preserve"}, "draft"),
        "choreography_draft": _motion(120, {"mode": "choreography", "style": "photoreal"}, "draft"),
        "rescene_draft": _motion(120, {"mode": "rescene", "style": "photoreal"}, "draft"),
        "rescene_realism_fast_final": _motion(120, {"mode": "rescene", "style": "photoreal",
                                                    "preset": "realism_fast", "use_cast": True}, "final",
                                              pictures=[asset("rin_side.png")]),
        "replace_fast_sharp_final": _motion(120, {"mode": "replace", "style": "photoreal",
                                                  "preset": "fast_sharp"}, "final"),
    }


@scenario
def sprite_draft():
    """Sprite Draft: the other built-in user of <Video 1>, through the motion guide."""
    project = new("hyperflow", "9:16")
    hero = P.add_cast(project, dict(asset("rin.png"), name="Rin", description="a pixel knight"))
    made, _ = clip(project, action="@Rin runs.", camera="", sound="", cast=[hero["id"]],
                   sprite={"direction": "E", "camera": "rpg", "poses": 7})
    return {"draft": render(project, made["id"], "draft")}


@scenario
def sizes_style_markers_and_refmod():
    """A Sharp final, chosen sizes, a style timeline in both passes, and a cast RefMod."""
    out = {}
    project = new(sizes={"final": "sharp"})
    made, _ = cast_clip(project)
    out["sharp_final"] = render(project, made["id"], "final")
    project = new(sizes={"draft": "medium", "final": "large"})
    made, _ = cast_clip(project)
    out["own_sizes_draft"] = render(project, made["id"], "draft")
    out["own_sizes_final"] = render(project, made["id"], "final")
    project = new()
    made, _ = cast_clip(project, style_markers=[{"frame": 0, "style": "Watercolor"},
                                                {"frame": 68, "style": "Clay animation"}])
    out["style_markers_final"] = render(project, made["id"], "final")
    project = new()
    made, _ = cast_clip(project)
    P.update_cast(project, made["cast"][1], {"refmod": {"file": "golden_mod", "strength": 0.8}})
    out["refmod_final"] = render(project, made["id"], "final")
    return out


@scenario
def profile_matrix():
    """Every baseline built-in profile, prompt-only and with cast, draft and final."""
    out = {}
    for profile in BASELINE_PROFILES:
        project = new(profile)
        plain, _ = clip(project)
        refs, _ = cast_clip(project)
        for label, made in (("plain", plain), ("cast", refs)):
            for quality in ("draft", "final"):
                out["%s_%s_%s" % (profile, label, quality)] = render(project, made["id"], quality)
    return out
