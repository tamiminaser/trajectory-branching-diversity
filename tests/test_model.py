"""Tests that need SD 3.5 Medium weights. Skipped automatically without Hugging Face access."""
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.model


def _access() -> bool:
    try:
        from huggingface_hub import hf_hub_download
        from src.models import load_config
        c = load_config()
        hf_hub_download(c["model_id"], "model_index.json", revision=c["revision"])
        return True
    except Exception:
        return False


pytestmark = [pytest.mark.model,
              pytest.mark.skipif(not _access(), reason="no access to gated SD 3.5 Medium weights")]


@pytest.fixture(scope="module")
def setup():
    from src.cache import embed_prompts, load_prompts
    from src.models import load_config, load_sampler, load_scheduler, latent_shape
    from src.scheduler import make_schedule
    cfg = load_config()
    cfg["num_steps"] = 8
    p = load_prompts()[0]
    embed_prompts(cfg, [p])
    sampler = load_sampler(cfg)
    sched = make_schedule(8, load_scheduler(cfg))
    from src.cache import load_embeds
    emb = load_embeds(cfg, p["id"], sampler.device, getattr(torch, cfg["dtype"]))
    return cfg, sampler, sched, emb, latent_shape(cfg)


def test_same_seed_same_image(setup):
    cfg, s, sched, emb, shape = setup
    z1 = s.generate(5, emb, sched, shape, decode=False)[0]
    z2 = s.generate(5, emb, sched, shape, decode=False)[0]
    assert torch.allclose(z1, z2, atol=1e-2)
    assert not torch.isnan(z1).any()


def test_matches_stock_pipeline(setup):
    """Our loop must agree with StableDiffusion3Pipeline for the same latents and embeddings."""
    from diffusers import StableDiffusion3Pipeline
    from src.generation import make_noise
    cfg, s, sched, emb, shape = setup
    pipe = StableDiffusion3Pipeline.from_pretrained(
        cfg["model_id"], revision=cfg["revision"], transformer=s.transformer, vae=None,
        text_encoder=None, text_encoder_2=None, text_encoder_3=None,
        tokenizer=None, tokenizer_2=None, tokenizer_3=None, torch_dtype=getattr(torch, cfg["dtype"]))
    pipe.to(s.device)
    z0 = make_noise(11, shape)
    out = pipe(prompt_embeds=emb.prompt_embeds, negative_prompt_embeds=emb.neg_prompt_embeds,
               pooled_prompt_embeds=emb.pooled, negative_pooled_prompt_embeds=emb.neg_pooled,
               latents=z0.to(s.device, getattr(torch, cfg["dtype"])), num_inference_steps=8,
               guidance_scale=cfg["guidance_scale"], output_type="latent").images.float().cpu()
    ours, _ = s.denoise(z0, emb, sched)
    # bf16 sampling is sensitive: a 0.1% input change moves the stock output by ~6% (measured on MPS).
    # Our loop keeps fp32 latent state, so require agreement within 2x that measured noise floor.
    with torch.no_grad():
        out2 = pipe(prompt_embeds=emb.prompt_embeds, negative_prompt_embeds=emb.neg_prompt_embeds,
                    pooled_prompt_embeds=emb.pooled, negative_pooled_prompt_embeds=emb.neg_pooled,
                    latents=(z0 * 1.001).to(s.device, getattr(torch, cfg["dtype"])), num_inference_steps=8,
                    guidance_scale=cfg["guidance_scale"], output_type="latent").images.float().cpu()
    assert torch.allclose(pipe.scheduler.timesteps.float().cpu(), sched.timesteps)
    rel = lambda a, b: float((a - b).abs().mean() / b.abs().mean())  # noqa: E731
    floor = rel(out2, out)
    assert rel(ours, out) < max(2 * floor, 0.02), (rel(ours, out), floor)


def test_resume_matches_original_on_model(setup):
    cfg, s, sched, emb, shape = setup
    from src.trajectory import make_states, resume
    k = sched.step_index(0.5)
    z, _, rec, _ = s.generate(3, emb, sched, shape, record_at={k}, decode=False)
    st = make_states("p", "r0", 3, rec, sched, s.guidance_scale, cfg["revision"])[k]
    zr, _, _ = resume(s, st, emb, sched, cfg["revision"], decode=False)
    assert torch.allclose(z, zr, atol=1e-2)


def test_resume_and_noise_resample_at_10pct_full_schedule(setup):
    """Pilot setting: 40-step schedule, branch at 10% (step 4). Unperturbed resume must match the
    original, and noise-resample with beta=0 must reproduce the cached latent."""
    from src import perturbations as P
    from src.models import load_scheduler
    from src.scheduler import make_schedule
    from src.trajectory import make_states, resume
    cfg, s, _, emb, shape = setup
    sched = make_schedule(40, load_scheduler(cfg))
    k = sched.step_index(0.10)
    assert k == 4
    z, _, rec, st = s.generate(3, emb, sched, shape, record_at={k}, decode=False)
    state = make_states("p", "r0", 3, rec, sched, s.guidance_scale, cfg["revision"], st.velocities)[k]
    zr, _, rst = resume(s, state, emb, sched, cfg["revision"], decode=False)
    assert rst.steps == 36
    assert torch.allclose(z, zr, atol=1e-2), float((z - zr).abs().max())
    same = P.noise_resample(state.latent, state.sigma, 0.0, 1, velocity=state.velocity).latent
    assert torch.allclose(same, state.latent, atol=1e-4)
