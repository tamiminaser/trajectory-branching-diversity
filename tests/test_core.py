"""Model-free tests using a tiny fake transformer."""
import numpy as np
import pytest
import torch

from src import perturbations as P
from src.generation import Embeds, Sampler, make_noise
from src.scheduler import make_schedule
from src.trajectory import ResumeMismatch, make_states, resume
from src.vendi import drr, excess_drr, group_vendi, reference_vendi, vendi_score
from src.statistics import hierarchical_bootstrap, non_inferior, paired_hierarchical_bootstrap

SHAPE = (1, 16, 8, 8)
REV = "test-rev"


def fake_transformer(hidden_states, timestep, encoder_hidden_states, pooled_projections, return_dict=False):
    # nonlinear, conditioning- and time-dependent velocity field
    cond_signal = encoder_hidden_states.float().mean(dim=(1, 2)).view(-1, 1, 1, 1)
    t = timestep.float().view(-1, 1, 1, 1) / 1000.0
    z = hidden_states.float()
    return (torch.tanh(z) * (1 - t) - 0.3 * z + cond_signal * 0.1,)


def make_emb(seed=0):
    g = torch.Generator().manual_seed(seed)
    return Embeds(torch.randn(1, 4, 8, generator=g), torch.randn(1, 8, generator=g),
                  torch.randn(1, 4, 8, generator=g), torch.randn(1, 8, generator=g))


@pytest.fixture
def sampler():
    return Sampler(fake_transformer, torch.device("cpu"), decode_fn=lambda z: z.clone(),
                   guidance_scale=4.5, compute_dtype=torch.float32)


def test_schedule_shape_and_shift():
    s = make_schedule(40, shift=3.0)
    assert s.sigmas.shape[0] == 41 and float(s.sigmas[-1]) == 0.0
    assert abs(float(s.sigmas[0]) - 1.0) < 1e-6
    assert (s.sigmas[:-1] > s.sigmas[1:]).all()


def test_same_seed_same_output_and_counter(sampler):
    s, emb = make_schedule(20), make_emb()
    z1, _, _, st = sampler.generate(7, emb, s, SHAPE)
    z2, _, _, _ = sampler.generate(7, emb, s, SHAPE)
    z3, _, _, _ = sampler.generate(8, emb, s, SHAPE)
    assert torch.equal(z1, z2) and not torch.equal(z1, z3)
    assert st.steps == 20 and st.forward_passes == 40


@pytest.mark.parametrize("frac", [0.1, 0.25, 0.4, 0.55, 0.7, 0.85])
def test_unperturbed_resume_reproduces_final_latent(sampler, frac):
    s, emb = make_schedule(40), make_emb()
    k = s.step_index(frac)
    z, _, rec, _ = sampler.generate(3, emb, s, SHAPE, record_at={k})
    state = make_states("p", "r0", 3, rec, s, 4.5, REV)[k]
    zr, _, st = resume(sampler, state, emb, s, REV)
    assert torch.equal(z, zr)
    assert st.steps == 40 - k


def test_resume_mismatch_raises(sampler):
    s, emb = make_schedule(40), make_emb()
    _, _, rec, _ = sampler.generate(3, emb, s, SHAPE, record_at={10})
    state = make_states("p", "r0", 3, rec, s, 4.5, REV)[10]
    with pytest.raises(ResumeMismatch):
        resume(sampler, state, emb, make_schedule(30), REV)
    with pytest.raises(ResumeMismatch):
        resume(sampler, state, emb, s, "other-rev")
    sampler.guidance_scale = 7.0
    with pytest.raises(ResumeMismatch):
        resume(sampler, state, emb, s, REV)


@pytest.mark.parametrize("op", sorted(P.OPERATORS))
def test_alpha_zero_equals_baseline_b(sampler, op):
    s, emb = make_schedule(40), make_emb()
    k = s.step_index(0.4)
    z, _, rec, st = sampler.generate(3, emb, s, SHAPE, record_at={k})
    state = make_states("p", "r0", 3, rec, s, 4.5, REV, st.velocities)[k]
    res = P.apply(op, state.latent, state.sigma, 0.0, seed=1, velocity=state.velocity)
    zr, _, _ = resume(sampler, state, emb, s, REV, latent_override=res.latent)
    if op in ("variance_mix", "noise_resample"):
        assert torch.allclose(res.latent, state.latent, atol=1e-5)
    assert torch.allclose(z, zr, atol=1e-4)


def test_velocity_recorded_matches_recomputation(sampler):
    s, emb = make_schedule(40), make_emb()
    k = s.step_index(0.25)
    _, _, rec, st = sampler.generate(3, emb, s, SHAPE, record_at={k})
    state = make_states("p", "r0", 3, rec, s, 4.5, REV, st.velocities)[k]
    v = sampler.velocity(state.latent, float(s.timesteps[k]), emb)
    assert torch.equal(state.velocity, v)


def test_noise_resample_stays_on_schedule():
    """With exact x0/eps (synthetic), z' must equal (1-s) x0 + s eps' with unit-RMS eps'."""
    shape = (1, 16, 64, 64)
    x0 = 0.8 * P.branch_noise(100, shape)
    eps = P.branch_noise(101, shape)
    for sig in (0.9, 0.6, 0.3):
        z = (1 - sig) * x0 + sig * eps
        v = eps - x0
        for b in (0.3, 0.6, 1.0):
            zp = P.noise_resample(z, sig, b, seed=7, velocity=v).latent
            resid = (zp - (1 - sig) * x0) / sig      # implied noise component
            assert abs(float(resid.pow(2).mean().sqrt()) - 1.0) < 0.02
            corr = float((resid * eps).mean() / (resid.std() * eps.std()))
            assert abs(corr - (1 - b * b) ** 0.5) < 0.02
    with pytest.raises(ValueError):
        P.noise_resample(z, 0.5, 0.5, 1)


def test_artifact_check_flags_block_noise():
    from PIL import Image
    from src.evaluation import block_hf_energy
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:512, 0:512]
    smooth = np.stack([128 + 60 * np.sin(xx / 40), 128 + 60 * np.cos(yy / 50), 100 + 0 * xx], -1)
    blocks = rng.integers(0, 255, (64, 64, 3)).repeat(8, 0).repeat(8, 1)
    clean = Image.fromarray(smooth.astype(np.uint8))
    bad = Image.fromarray((0.5 * smooth + 0.5 * blocks).astype(np.uint8))
    pixel_noise = Image.fromarray(np.clip(smooth + rng.normal(0, 10, smooth.shape), 0, 255).astype(np.uint8))
    hf = block_hf_energy([clean, bad, pixel_noise])
    assert hf[1] > 5 * hf[0]
    assert hf[1] > 5 * hf[2]             # block-scale noise dominates mild per-pixel grain


def test_branches_differ_with_independent_seeds(sampler):
    s, emb = make_schedule(40), make_emb()
    k = s.step_index(0.25)
    _, _, rec, _ = sampler.generate(3, emb, s, SHAPE, record_at={k})
    state = make_states("p", "r0", 3, rec, s, 4.5, REV)[k]
    outs = []
    for seed in (1, 2):
        res = P.apply("gaussian", state.latent, state.sigma, 0.5, seed)
        outs.append(resume(sampler, state, emb, s, REV, latent_override=res.latent)[0])
    assert not torch.allclose(outs[0], outs[1])
    assert not torch.equal(P.branch_noise(1, SHAPE), P.branch_noise(2, SHAPE))


def test_perturbation_rms_scaling():
    z = make_noise(0, (1, 16, 64, 64))
    r1 = P.gaussian(z, 0.5, 0.5, 1).rms_ratio
    r2 = P.gaussian(z, 0.5, 1.0, 1).rms_ratio
    assert abs(r2 / r1 - 2.0) < 1e-3
    na = P.noise_aware(z, 0.5, 1.0, 1).rms_ratio
    assert abs(na / r2 - 0.5) < 1e-3
    vm = P.variance_mix(z, 0.5, 0.5, 1).latent
    assert abs(float(vm.pow(2).mean().sqrt()) / float(z.pow(2).mean().sqrt()) - 1) < 0.05
    with pytest.raises(KeyError):
        P.apply("nope", z, 0.5, 0.5, 1)


def test_vendi_known_cases():
    n, d = 10, 32
    assert abs(vendi_score(np.tile(np.random.randn(1, d), (n, 1))) - 1.0) < 1e-6
    assert abs(vendi_score(np.eye(n)) - n) < 1e-6
    # ten equally populated mutually orthogonal clusters -> 10
    emb = np.repeat(np.eye(10), 5, axis=0)
    assert abs(vendi_score(emb) - 10) < 1e-6
    assert vendi_score(np.eye(3)[:1]) == 1.0


def test_drr_and_group_handling():
    assert drr(9.0, 10.0) == 0.9
    assert excess_drr(5.0, 1.0) is None
    assert abs(excess_drr(5.0, 9.0) - 0.5) < 1e-12
    emb = np.vstack([np.tile(np.eye(8)[0], (3, 1)), np.eye(8)[:3]])
    g = group_vendi(emb, ["a"] * 3 + ["b"] * 3)
    assert abs(g["a"] - 1) < 1e-6 and abs(g["b"] - 3) < 1e-6
    m, sd = reference_vendi(np.eye(20), 5, n_repeats=20)
    assert abs(m - 5) < 1e-6 and sd < 1e-6
    with pytest.raises(ValueError):
        reference_vendi(np.eye(4), 5)


def test_bootstrap_ci_and_pairing():
    rng = np.random.default_rng(0)
    data = {f"p{i}": {f"r{j}": 0.9 + 0.01 * rng.standard_normal() for j in range(5)} for i in range(5)}
    pt, (lo, hi) = hierarchical_bootstrap(data, n_boot=500)
    assert lo < pt < hi and 0.85 < lo and hi < 0.95
    ctrl = {p: {r: v + 0.1 for r, v in d.items()} for p, d in data.items()}
    pt2, ci = paired_hierarchical_bootstrap(data, ctrl, n_boot=200)
    assert abs(pt2 + 0.1) < 1e-9 and ci[1] - ci[0] < 1e-6   # paired: zero variance in differences
    assert non_inferior(ci, 0.15) and not non_inferior(ci, 0.05)
