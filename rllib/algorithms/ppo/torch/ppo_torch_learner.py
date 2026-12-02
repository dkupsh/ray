import logging
from typing import Any, Dict

import numpy as np

from ray.rllib.algorithms.ppo.ppo import (
    LEARNER_RESULTS_CURR_KL_COEFF_KEY,
    LEARNER_RESULTS_KL_KEY,
    LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY,
    LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY,
    PPOConfig,
)
from ray.rllib.algorithms.ppo.ppo_learner import PPOLearner
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner import ENTROPY_KEY, POLICY_LOSS_KEY, VF_LOSS_KEY
from ray.rllib.core.learner.torch.torch_learner import TorchLearner
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch
from ray.rllib.utils.numpy import SMALL_NUMBER
from ray.rllib.utils.torch_utils import explained_variance
from ray.rllib.utils.typing import ModuleID, TensorType


torch, nn = try_import_torch()

logger = logging.getLogger(__name__)


def _value_moments(targets, values, mask=None):
    """Row count and the first two moments of the targets and residuals.

    With a loss mask, only the rows that enter the loss count, so the summed
    moments do not depend on which micro-batch holds the other rows.
    """
    with torch.no_grad():
        targets = targets.reshape(-1).double()
        residuals = targets - values.reshape(-1).double()
        if mask is not None:
            # A recurrent batch's mask has the same [batch, time] layout.
            mask = mask.reshape(-1)
            targets, residuals = targets[mask], residuals[mask]
        return torch.stack(
            [
                targets.new_tensor(targets.numel()),
                targets.sum(),
                targets.square().sum(),
                residuals.sum(),
                residuals.square().sum(),
            ]
        )


def _explained_variance_from_moments(moments):
    """`explained_variance()` of all rows whose moments were summed."""
    count, target_sum, target_squares, residual_sum, residual_squares = moments
    target_var = (target_squares - target_sum.square() / count) / (count - 1)
    residual_var = (residual_squares - residual_sum.square() / count) / (count - 1)
    explained = 1 - residual_var / (target_var + SMALL_NUMBER)
    return torch.clamp(explained, min=-1.0).float()


class PPOTorchLearner(PPOLearner, TorchLearner):
    """Implements torch-specific PPO loss logic on top of PPOLearner.

    This class implements the ppo loss under `self.compute_loss_for_module()`.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Summed value-fit moments of the minibatch being accumulated.
        self._value_moments = {}

    @override(TorchLearner)
    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: PPOConfig,
        batch: Dict[str, Any],
        fwd_out: Dict[str, TensorType],
    ) -> TensorType:
        module = self.module[module_id].unwrapped()

        # Possibly apply masking to some sub loss terms and to the total loss term
        # at the end. Masking could be used for RNN-based model (zero padded `batch`)
        # and for PPO's batched value function (and bootstrap value) computations,
        # for which we add an (artificial) timestep to each episode to
        # simplify the actual computation.
        if Columns.LOSS_MASK in batch:
            mask = batch[Columns.LOSS_MASK]
            num_valid = torch.sum(mask)

            def possibly_masked_mean(data_):
                return torch.sum(data_[mask]) / num_valid

        else:
            possibly_masked_mean = torch.mean

        action_dist_class_train = module.get_train_action_dist_cls()
        action_dist_class_exploration = module.get_exploration_action_dist_cls()

        curr_action_dist = action_dist_class_train.from_logits(
            fwd_out[Columns.ACTION_DIST_INPUTS], model=module
        )
        # TODO (sven): We should ideally do this in the LearnerConnector (separation of
        #  concerns: Only do things on the EnvRunners that are required for computing
        #  actions, do NOT do anything on the EnvRunners that's only required for a
        #   training update).
        prev_action_dist = action_dist_class_exploration.from_logits(
            batch[Columns.ACTION_DIST_INPUTS], model=module
        )

        logp_ratio = torch.exp(
            curr_action_dist.logp(
                batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]
        )

        # Only calculate kl loss if necessary (kl-coeff > 0.0).
        if config.use_kl_loss:
            action_kl = prev_action_dist.kl(curr_action_dist)
            mean_kl_loss = possibly_masked_mean(action_kl)
        else:
            mean_kl_loss = torch.tensor(0.0, device=logp_ratio.device)

        curr_entropy = curr_action_dist.entropy()
        mean_entropy = possibly_masked_mean(curr_entropy)

        surrogate_loss = torch.min(
            batch[Postprocessing.ADVANTAGES] * logp_ratio,
            batch[Postprocessing.ADVANTAGES]
            * torch.clamp(logp_ratio, 1 - config.clip_param,
                          1 + config.clip_param),
        )

        # Compute a value function loss.
        if config.use_critic:
            value_fn_out = module.compute_values(
                batch, embeddings=fwd_out.get(Columns.EMBEDDINGS)
            )
            vf_loss = torch.pow(
                value_fn_out - batch[Postprocessing.VALUE_TARGETS], 2.0)
            vf_loss_clipped = torch.clamp(vf_loss, 0, config.vf_clip_param)
            mean_vf_loss = possibly_masked_mean(vf_loss_clipped)
            mean_vf_unclipped_loss = possibly_masked_mean(vf_loss)
        # Ignore the value function -> Set all to 0.0.
        else:
            z = torch.tensor(0.0, device=surrogate_loss.device)
            value_fn_out = mean_vf_unclipped_loss = vf_loss_clipped = mean_vf_loss = z

        total_loss = possibly_masked_mean(
            -surrogate_loss
            + config.vf_loss_coeff * vf_loss_clipped
            - (
                self.entropy_coeff_schedulers_per_module[module_id].get_current_value(
                )
                * curr_entropy
            )
        )

        # Add mean_kl_loss (already processed through `possibly_masked_mean`),
        # if necessary.
        if config.use_kl_loss:
            total_loss += self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss

        # Log important loss stats.
        # <- single items (should not be mean/ema-reduced over time).
        self.log_row_means(
            module_id,
            {
                POLICY_LOSS_KEY: -possibly_masked_mean(surrogate_loss),
                VF_LOSS_KEY: mean_vf_loss,
                LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY: mean_vf_unclipped_loss,
                ENTROPY_KEY: mean_entropy,
                LEARNER_RESULTS_KL_KEY: mean_kl_loss,
            },
        )
        if self.accumulates_gradients():
            # A micro-batch's explained variance is not a row mean. Sum the
            # value fit's moments over the loss rows and log the minibatch's
            # explained variance once its gradients are postprocessed.
            self._value_moments[module_id] = self._value_moments.get(
                module_id, 0
            ) + _value_moments(
                batch[Postprocessing.VALUE_TARGETS],
                value_fn_out,
                batch.get(Columns.LOSS_MASK),
            )
        else:
            self.metrics.log_value(
                (module_id, LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY),
                explained_variance(batch[Postprocessing.VALUE_TARGETS], value_fn_out),
                window=1,
            )
        # Return the total loss.
        return total_loss

    @override(TorchLearner)
    def postprocess_gradients_for_module(self, *, module_id, config=None, **kwargs):
        moments = self._value_moments.pop(module_id, None)
        if moments is not None:
            self.metrics.log_value(
                (module_id, LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY),
                _explained_variance_from_moments(moments),
                window=1,
            )
        return super().postprocess_gradients_for_module(
            module_id=module_id, config=config, **kwargs
        )

    @override(PPOLearner)
    def _update_module_kl_coeff(
        self,
        *,
        module_id: ModuleID,
        config: PPOConfig,
        kl_loss: float,
    ) -> None:
        if np.isnan(kl_loss):
            logger.warning(
                f"KL divergence for Module {module_id} is non-finite, this "
                "will likely destabilize your model and the training "
                "process. Action(s) in a specific state have near-zero "
                "probability. This can happen naturally in deterministic "
                "environments where the optimal policy has zero mass for a "
                "specific action. To fix this issue, consider setting "
                "`kl_coeff` to 0.0 or increasing `entropy_coeff` in your "
                "config."
            )

        # Update the KL coefficient.
        curr_var = self.curr_kl_coeffs_per_module[module_id]
        if kl_loss > 2.0 * config.kl_target:
            # TODO (Kourosh) why not 2?
            curr_var.data *= 1.5
        elif kl_loss < 0.5 * config.kl_target:
            curr_var.data *= 0.5

        # Log the updated KL-coeff value.
        self.metrics.log_value(
            (module_id, LEARNER_RESULTS_CURR_KL_COEFF_KEY),
            curr_var.item(),
            window=1,
        )
