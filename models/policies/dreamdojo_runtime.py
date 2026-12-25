"""DreamDojo RF rollout: frozen UniPC prefix, one Gaussian action, ODE suffix.

The UniPC history is part of the state, and is copied for PPO replay. This is
not initial-noise resampling and not the EDM parameterization used by Genie.
"""
import copy
import math
from pathlib import Path

import torch

from data.agibot_dreamdojo import chunk_view


ACTION_LORA_TARGETS = [f"{module}.{layer}" for module in
    ("action_embedder_B_D", "action_embedder_B_3D") for layer in ("fc1", "fc2")]


def empty_text_signature(config):
    return dict(prompt="", checkpoint=str(config.ckpt_path),
                strategy=str(config.embedding_concat_strategy), n_layers_per_group=config.n_layers_per_group)


def save_empty_text_embedding(path, embedding, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        torch.save(dict(embedding=embedding.detach().cpu(), **empty_text_signature(config)), stream)


def load_empty_text_embedding(path, config):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if any(saved.get(k) != v for k, v in empty_text_signature(config).items() if k != "checkpoint") or Path(saved["checkpoint"]).name != Path(config.ckpt_path).name:
        raise ValueError("Empty-text cache does not match the official text encoder configuration")
    value = saved["embedding"]
    if value.ndim != 3 or value.shape[:2] != (1, 512) or not torch.isfinite(value).all():
        raise ValueError("Invalid empty-text embedding")
    return value


class CachedEmptyTextEncoder:
    """Preserve the official CLI's empty-prompt API without online Qwen/FSDP."""
    def __init__(self, embedding):
        self.embedding = embedding

    def compute_text_embeddings_online(self, data_batch, input_caption_key):
        captions = data_batch[input_caption_key]
        if not captions or any(text != "" for text in captions):
            raise ValueError("This cache is only valid for the fixed empty prompt")
        return self.embedding.expand(len(captions), -1, -1)


def policy_lora_config(config):
    from peft import LoraConfig
    targets = ["q_proj", "k_proj", "v_proj", "output_proj", "mlp.layer1", "mlp.layer2"]
    if config.get("train_action_lora", False):
        targets += ACTION_LORA_TARGETS
    return LoraConfig(r=config["lora_rank"], lora_alpha=config.get("lora_alpha", config["lora_rank"]),
                      lora_dropout=0.0, target_modules=targets)


def adapter_state_dict(net):
    return {name: p.detach().cpu().clone() for name, p in net.named_parameters() if p.requires_grad}


@torch.no_grad()
def load_adapter_state_dict(net, state):
    parameters = {name: p for name, p in net.named_parameters() if p.requires_grad}
    if parameters.keys() != state.keys():
        raise ValueError("Adapter checkpoint keys do not match the active trainable policy")
    for name, parameter in parameters.items():
        if parameter.shape != state[name].shape:
            raise ValueError(f"Adapter checkpoint shape mismatch: {name}")
        parameter.copy_(state[name])
    torch.clear_autocast_cache()


def transition_mean(scheduler, velocity, latent, step, eta):
    t, next_t = map(float, scheduler.sigmas[step:step+2])
    if not 0 <= next_t < t < 1 or eta < 0:
        raise ValueError(f"Invalid RF transition {t} -> {next_t}, eta={eta}")
    deterministic = scheduler.step(velocity.unsqueeze(0), scheduler.timesteps[step],
                                   latent, return_dict=False)[0].squeeze(0)
    exploration = eta * math.sqrt(t / (1-t))
    correction = exploration**2 / (2*t) * (latent + (1-t)*velocity) * (next_t-t)
    return deterministic + correction, latent.new_tensor(exploration * math.sqrt(t-next_t))


def full_resample_mean(scheduler, velocity, latent, step):
    """Replace the entire noise component at t, then continue with ODE.

    For RF x_t=(1-t)x_0+t*epsilon, use the policy's clean estimate and draw
    a fresh epsilon for the whole latent. This matches the all-step dispersion
    probe, not a small Brownian increment or pure-Gaussian reset at mid-t.
    """
    t, next_t = map(float, scheduler.sigmas[step:step+2])
    if not 0 <= next_t < t < 1:
        raise ValueError(f"Full re-noise needs 0 <= next_t < t < 1, got {t} -> {next_t}")
    clean = latent - t * velocity
    return (1-t) * clean, latent.new_tensor(t)


def restart_unipc_after_jump(scheduler):
    """Discard history across an SDE discontinuity, NOT the remaining time grid.

    UniC otherwise corrects the new noisy state back toward the pre-jump
    trajectory. The next step must bootstrap at order one from the actual
    sampled state; subsequent deterministic steps rebuild their own history.
    Prefix history is still retained separately for policy/reference replay.
    """
    scheduler.last_sample = None
    scheduler.model_outputs = [None] * scheduler.config.solver_order
    scheduler.timestep_list = [None] * scheduler.config.solver_order
    scheduler.lower_order_nums = 0


def future_logprob(action, mean, std):
    # Latent frame zero is replaced by GT in denoise; it is not a policy action.
    if float(std) <= 0:
        raise ValueError("PPO requires a nonzero transition standard deviation")
    z = (action.detach()[:, :, 1:].float() - mean[:, :, 1:].float()) / std
    return (-0.5*z.square() - torch.log(std) - 0.5*math.log(2*math.pi)).mean()


class DreamDojoRuntime:
    def __init__(self, config):
        from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
        from peft import get_peft_model
        self.config = config
        experiment_opts = [f"model.config.load_lam={str(config.get('load_lam', True)).lower()}"]
        if config.get("text_embedding_cache"):
            experiment_opts.append("model.config.text_encoder_config.compute_online=false")
        if config.get("attention_backend"):
            # Official built-in backend; CP=1 here, so torch SDPA needs no A2A.
            experiment_opts.append(f"model.config.net.atten_backend={config['attention_backend']}")
        self.cli = Video2WorldInference(
            experiment_name=config.get("experiment_name", "dreamdojo_2b_480_640_agibot"),
            ckpt_path=config["checkpoint"],
            s3_credential_path="", context_parallel_size=1,
            config_file="cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py",
            # Native robot checkpoints use measured actions, not LAM inference.
            experiment_opts=experiment_opts,
        )
        self.model = self.cli.model
        if config.get("text_embedding_cache"):
            embedding = load_empty_text_embedding(config["text_embedding_cache"], self.model.config.text_encoder_config)
            self.model.text_encoder = CachedEmptyTextEncoder(embedding.cuda().to(torch.bfloat16))
            print(f"Loaded official empty-text cache: {config['text_embedding_cache']}; online Qwen disabled", flush=True)
        self.model.requires_grad_(False)
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        self.model.net = get_peft_model(self.model.net, policy_lora_config(config))
        for parameter in self.model.net.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        # Dropout must be off for rollout/replay consistency. eval does not disable grads.
        self.model.eval()
        self.parameters = [p for p in self.model.net.parameters() if p.requires_grad]
        self.action_parameters = [p for name, p in self.model.net.named_parameters()
                                  if p.requires_grad and "action_embedder_" in name]
        if config.get("train_action_lora", False):
            for target in ACTION_LORA_TARGETS:
                if not any(target + ".lora_" in name and p.requires_grad
                           for name, p in self.model.net.named_parameters()):
                    raise RuntimeError(f"Missing trainable action LoRA: {target}")
        if not self.parameters:
            raise RuntimeError("No trainable DreamDojo LoRA parameters")
        # The official text encoder becomes FSDP when world_size>1. All ranks
        # encode our constant empty prompt ONCE here; per-rank eval must not
        # enter its collectives again when only some ranks have a video to infer.
        with torch.no_grad():
            if self.model.text_encoder is not None:
                self.text_embedding = self.model.text_encoder.compute_text_embeddings_online(
                    data_batch={"ai_caption": [""], "images": None}, input_caption_key="ai_caption")
            else:
                from cosmos_predict2._src.predict2.inference.video2world import get_text_embedding
                self.text_embedding = get_text_embedding("")
            self.text_embedding = self.text_embedding.cuda().to(torch.bfloat16)
        print(f"DreamDojo {config.get('embodiment', 'agibot')} 2B loaded; "
              f"trainable LoRA parameters={sum(p.numel() for p in self.parameters)}, "
              f"action LoRA parameters={sum(p.numel() for p in self.action_parameters)}", flush=True)

    @torch.no_grad()
    def prepare(self, data, initial_seed):
        from cosmos_predict2._src.imaginaire.utils import misc
        from cosmos_predict2._src.predict2.conditioner import DataType
        # Official CLI draws an FPS token in [16,32), unrelated to video FPS.
        # Seed that draw locally so prefix/replay are reproducible. Cache text
        # to avoid rank-subset FSDP collectives during validation.
        height, width = data["video"].shape[-2:]
        batch = dict(dataset_name="video_data", video=data["video"].unsqueeze(0),
            camera=None, action=data["action"].unsqueeze(0).cuda().to(torch.bfloat16),
            fps=torch.randint(16, 32, (1,), generator=torch.Generator().manual_seed(initial_seed)).cuda().to(torch.bfloat16),
            padding_mask=torch.zeros(1, 1, height, width, device="cuda", dtype=torch.bfloat16),
            num_conditional_frames=1, lam_video=None, t5_text_embeddings=self.text_embedding)
        self.model._normalize_video_databatch_inplace(batch)
        self.model._augment_image_dim_inplace(batch)
        self.last_batch = batch
        condition, _ = self.model.conditioner.get_condition_uncondition(batch)
        condition = condition.edit_data_type(DataType.VIDEO)
        _, x0, _ = self.model.get_data_and_condition(batch)
        condition = condition.set_video_condition(
            gt_frames=x0, random_min_num_conditional_frames=self.model.config.min_num_conditional_frames,
            random_max_num_conditional_frames=self.model.config.max_num_conditional_frames,
            num_conditional_frames=1, conditional_frames_probs=self.model.config.conditional_frames_probs)
        condition = condition.edit_for_inference(is_cfg_conditional=True, num_conditional_frames=1)
        _, condition, _, _ = self.model.broadcast_split_for_model_parallelsim(x0, condition, None, None)
        # Frozen encoder features must still be ordinary tensors for LoRA replay
        # (upstream encoders may create them under inference_mode).
        condition = copy.deepcopy(condition)
        noise = misc.arch_invariant_rand(tuple(x0.shape), torch.float32, "cuda", initial_seed)
        scheduler = copy.deepcopy(self.model.sample_scheduler)
        scheduler.set_timesteps(self.config["denoise_steps"], device="cuda", shift=5.0,
            use_kerras_sigma=self.model.config.use_kerras_sigma_at_inference)
        return noise, condition, scheduler

    def velocity(self, noise, latent, timestep, condition):
        # Identical to official guidance=0, without its unnecessary uncond forward.
        return self.model.denoise(noise, latent, timestep.reshape(1, 1), condition)

    @torch.no_grad()
    def prefix(self, data, initial_seed, step):
        noise, condition, scheduler = self.prepare(data, initial_seed)
        latent = noise.clone()
        for i in range(step):
            velocity = self.velocity(noise, latent, scheduler.timesteps[i], condition)
            latent, _ = transition_mean(scheduler, velocity, latent, i, 0.0)
        return dict(noise=noise, condition=condition, scheduler=scheduler, latent=latent.detach(), step=step)

    def mean(self, state, eta, mode="sde"):
        scheduler = copy.deepcopy(state["scheduler"])
        velocity = self.velocity(state["noise"], state["latent"], scheduler.timesteps[state["step"]], state["condition"])
        if mode == "sde":
            mean, std = transition_mean(scheduler, velocity, state["latent"], state["step"], eta)
        elif mode == "full_resample":
            mean, std = full_resample_mean(scheduler, velocity, state["latent"], state["step"])
        else:
            raise ValueError(f"Unknown branch transition mode: {mode}")
        return mean, std, scheduler

    @torch.no_grad()
    def infer(self, data, seed):
        state = self.prefix(data, seed, self.config["denoise_steps"])
        return self.decode(state["latent"])

    @torch.no_grad()
    def rollout_context(self, data, seed):
        """Official autoregressive feedback, stopping before the last chunk.

        The CLI uses seed=action_offset (0,12,24,...).  Add the caller's
        initial seed to keep the existing random-train/fixed-val seed panel.
        The final chunk is returned for either policy branching or ODE eval.
        """
        count = int(data.get("chunks", 1))
        previous = None
        for index in range(count):
            current = chunk_view(data, index)
            if previous is not None:
                current["video"][:, 0] = torch.from_numpy(previous).permute(2, 0, 1)
            chunk_seed = (int(seed) + 12 * index) % (2**31)
            if index == count - 1:
                return dict(current, rollout_chunks=count,
                            rollout_seeds=[(int(seed) + 12*i) % (2**31) for i in range(count)],
                            final_chunk_seed=chunk_seed)
            # decode() uses the official uint8 truncation before feedback.
            previous = self.infer(current, chunk_seed)[-1].copy()

    @torch.no_grad()
    def decode(self, latent):
        prediction = self.model.decode(latent)
        # Official action_conditioned.py truncates, rather than rounds, uint8.
        return ((prediction[0].float()+1)/2).clamp(0, 1).permute(1, 2, 3, 0).mul(255).byte().cpu().numpy()
