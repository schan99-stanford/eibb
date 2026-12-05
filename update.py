import torch
from torch.distributions import Categorical
import math
import time
#
import evaluation
import util
import sl
from bridge_game import Calls


def update_step(traj_batch, advantage, learner_model, runner_state, optimizer, config):
    def _update_epoch(flattened_advantage, flattened_value, flattened_target, flattened_action,
                    flattened_log_prob, flattened_obs, flattened_legal_action_mask, flattened_pcp, 
                    flattened_partner_hand, flattened_is_all_pass_bid):
        def _update_minibatch(mb_advantage, mb_value, mb_target, mb_action, mb_log_prob, mb_obs, 
                              mb_legal_action_mask, mb_pcp, mb_partner_hand, mb_is_all_pass_bid):
            def _loss_fn():
                def calculate_actor_loss(ratio):
                    def reward_scaling(gae):
                        return (gae - gae.mean()) / (gae.std() + 1e-8)
                    
                    gae = reward_scaling(mb_advantage)
                    # clipped policy loss
                    actor_loss1 = ratio * gae
                    actor_loss2 = torch.clamp(
                        ratio, 
                        1.0 - config["clip_eps"], 
                        1.0 + config["clip_eps"]
                    ) * gae
                    actor_loss = -torch.minimum(actor_loss1, actor_loss2)
                    actor_loss = actor_loss.mean()
                    return actor_loss

                def calculate_value_loss(new_value):
                    value_pred_clipped = mb_value + (new_value - mb_value).clip(
                        -config["clip_eps"], config["clip_eps"]
                    )
                    value_losses = torch.square(new_value - mb_target)
                    value_losses_clipped = torch.square(value_pred_clipped - mb_target)
                    value_loss = (
                        0.5 * torch.maximum(value_losses, value_losses_clipped).mean()
                    )
                    return value_loss

                def calculate_entropy_loss(new_logits):
                    illegal_action_masked_logits = new_logits.masked_fill(mb_legal_action_mask == False, float('-inf'))
                    illegal_action_masked_pi = Categorical(logits=illegal_action_masked_logits)
                    entropy = illegal_action_masked_pi.entropy().mean()
                    target_entropy = config["target_entropy"]
                    if target_entropy is not None:
                        entropy = target_entropy - entropy
                        # if (entropy > target_entropy):
                        #     negative amount
                        # else:
                        #     positive amount

                    # entropy will be multiplied by a negative constant
                    return entropy

                def calculate_illegal_action_loss(new_logits):
                    EPS = 1e-8
                    pi = Categorical(logits=new_logits)
                    illegal_action_probabilities = pi.probs * ~mb_legal_action_mask
                    illegal_action_loss = torch.sqrt(torch.mean(illegal_action_probabilities**2) + EPS) / 2.0
                    return illegal_action_loss

                def calculate_estimation_loss():
                    total_loss, _, _ = sl.loss_enn(config, mb_pcp, None, None, mb_partner_hand, 0)
                    return total_loss/52.0

                def calculate_is_all_pass_bid_loss():
                    # pct = (mb_action == Calls.PASS).float().mean()
                    pct = mb_is_all_pass_bid.float().mean()
                    max_pct = config["max_all_bid_pass_pct"]
                    if max_pct is not None:
                        # if pct exceeds max then it is positive
                        # if pct is below max then it is zero and ignored
                        pct = max(0, pct - max_pct)
                    # pct will be multipled by a positive constant to generate a loss
                    return pct

                # _loss_fn MAIN
                # RERUN NETWORK: recalculate using the updated model
                new_logits, new_value, _ = learner_model(mb_obs)

                # Choose temperature of 0 to be deterministic, not config["prior_t"]
                new_action, new_log_prob, new_masked_logits = evaluation.policy(new_logits, mb_legal_action_mask, 0.)

                # Clamp the delta to prevent exp(log_ratio) and approx_kl from overflowing
                # Values between -20 and 20 are usually safe for float32
                # Note that exp(20) is still 485 million
                delta_log_prob = torch.clamp(new_log_prob - mb_log_prob, min=-20, max=20)
                ratio = torch.exp(delta_log_prob)

                # approx_kl is not part of the total_loss but is a stability metric
                approx_kl = ((ratio - 1) - delta_log_prob).mean()
                threshold = config["max_approx_kl"]
                if (threshold is not None) and (approx_kl > threshold):
                    raise ValueError(f"approx_kl {approx_kl} exceeds threshold {threshold}")

                actor_loss = calculate_actor_loss(ratio)
                threshold = config["max_actor_loss"]
                if (threshold is not None) and (actor_loss > threshold):
                    raise ValueError(f"actor_loss {actor_loss} exceeds threshold {threshold}")

                value_loss = calculate_value_loss(new_value)
                threshold = config["max_value_loss"]
                if (threshold is not None) and (value_loss > threshold):
                    raise ValueError(f"value_loss {value_loss} exceeds threshold {threshold}")

                entropy = calculate_entropy_loss(new_logits)
                illegal_action_loss = calculate_illegal_action_loss(new_logits)
                estimation_loss = calculate_estimation_loss()
                bid_pass_pct = calculate_is_all_pass_bid_loss()

                total_loss = (
                    actor_loss
                    + config["vf_coef"] * value_loss
                    - config["ent_coef"] * entropy
                    + config["illegal_action_l2norm_coef"] * illegal_action_loss
                    + config["estimation_coef"] * estimation_loss
                    + config["bid_pass_coef"] * bid_pass_pct
                )

                # metrics for progress tracking
                aux_metrics = {
                    "value_loss":   value_loss,
                    "actor_loss":   actor_loss,
                    "entropy":      entropy,
                    "approx_kl":    approx_kl,   
                    "clipflacs":    (torch.abs(ratio - 1.0) > config["clip_eps"]).to(torch.float32).mean(),
                    "illegal_action_loss":  illegal_action_loss,
                    "estimation_loss": estimation_loss,
                    "bid_pass_pct": bid_pass_pct,
                }
                if any(isinstance(v, (int, float)) and math.isinf(v) for v in aux_metrics.values()):
                    print("!!!! aux_metrics has inf value", aux_metrics)
                    raise ValueError("aux_metrics has inf value.")
                return total_loss, aux_metrics 

            # _update_minibatch MAIN
            try:
                optimizer.zero_grad()

                # Forward pass & Loss
                total_loss, aux_metrics  = _loss_fn()

                # Backward pass (The equivalent of calling the grad_fn)
                total_loss.backward()

                # Porting optax.clip_by_global_norm(args.max_grad_norm)
                if config["global_gradient_clipping"]:
                    torch.nn.utils.clip_grad_norm_(
                        learner_model.parameters(),
                        config["max_grad_norm"]
                    )

                # Update model weights
                optimizer.step()
                # update model version
                learner_model.increment_version()

                # convert from tensor to Python scalar
                for k in aux_metrics:
                    aux_metrics[k] = aux_metrics[k].item()
                aux_metrics["total_loss"] = total_loss.item()
                # print("aux_metrics,", ", ".join(f"{k}: {v:.4f}" for k, v in aux_metrics.items()))
                return aux_metrics
            except Exception as e:
                raise e

        # update_epoch MAIN
        # reate a shuffled index list for the entire pool
        row_count = flattened_advantage.shape[0]
        indices = torch.randperm(row_count, device=config["device"])

        # Reorder everything using these indices to keep them synchronized
        shuffled_advantage = flattened_advantage[indices]
        shuffled_value = flattened_value[indices]
        shuffled_target = flattened_target[indices]
        shuffled_action = flattened_action[indices]
        shuffled_log_prob = flattened_log_prob[indices]
        shuffled_obs = flattened_obs[indices]
        shuffled_legal_action_mask = flattened_legal_action_mask[indices]
        shuffled_pcp = flattened_pcp[indices]
        shuffled_partner_hand = flattened_partner_hand[indices]
        shuffled_is_all_pass_bid = flattened_is_all_pass_bid[indices]

        # process in multiple minibatches
        row_count = flattened_advantage.shape[0]
        batch_size = 1 if row_count <= config["num_minibatches"] else row_count // config["num_minibatches"]

        # Loop multiple times to process all samples in chunks
        epoch_metrics_sum = {}
        num_minibatches = 0
        count = 0
        for start in range(0, row_count, batch_size):
            count += 1
            end = start + batch_size

            # Extract the current chunk
            mb_advantage = shuffled_advantage[start:end]
            mb_value = shuffled_value[start:end]
            mb_target = shuffled_target[start:end]
            mb_action = shuffled_action[start:end]
            mb_log_prob = shuffled_log_prob[start:end]
            mb_obs = shuffled_obs[start:end]
            mb_legal_action_mask = shuffled_legal_action_mask[start:end]
            mb_pcp = shuffled_pcp[start:end]
            mb_partner_hand = shuffled_partner_hand[start:end]
            mb_is_all_pass_bid = shuffled_is_all_pass_bid[start:end]

            # Perform the update logic (Loss calculation -> Backward -> Optimizer Step)
            try:
                aux_metrics = _update_minibatch(mb_advantage, mb_value, mb_target, mb_action, mb_log_prob, mb_obs, 
                                                mb_legal_action_mask, mb_pcp, mb_partner_hand, mb_is_all_pass_bid)
                if aux_metrics is not None:
                    num_minibatches += 1
                    if not epoch_metrics_sum:
                        # First iteration: initialize the keys
                        epoch_metrics_sum = {k: v for k, v in aux_metrics.items()}
                    else:
                        # add to sum
                        for k, v in aux_metrics.items():
                            epoch_metrics_sum[k] += v
                else:
                    print("!!!! Skip minibatch", start)
            except Exception as e:
                print("!!!! Skip minibatch", start, "_update_minibatch error", e)

        # average aux_metrics and return
        # print(f"{num_minibatches}/{count} minibatch ({100*num_minibatches/count:.2f}%) passed")
        if (num_minibatches == 0):
            return None
        else:
            epoch_metrics = {k: v / num_minibatches for k, v in epoch_metrics_sum.items()}
            # epoch_metrics = {'value_loss', 'actor_loss', 'entropy', 'approx_kl', 'clipflacs', 'illegal_action_loss', 'total_loss'}
            epoch_metrics["minibatch_acceptance"] = num_minibatches/count
            return epoch_metrics
        
    # update_step MAIN
    optimizer.zero_grad()
    learner_model.train()

    flattened_advantage  = advantage.flatten(0, 1).detach()
    flattened_value = torch.stack([t.value for t in traj_batch]).flatten(0, 1).detach()
    flattened_target = flattened_advantage  + flattened_value
    flattened_action = torch.stack([t.action for t in traj_batch]).flatten(0, 1).detach()
    flattened_log_prob = torch.stack([t.log_prob for t in traj_batch]).flatten(0, 1).detach()
    flattened_obs = torch.stack([t.obs for t in traj_batch]).flatten(0, 1).detach()
    flattened_legal_action_mask = torch.stack([t.legal_action_mask for t in traj_batch]).flatten(0, 1).detach()
    flattened_pcp = torch.stack([t.pcp for t in traj_batch]).flatten(0, 1).detach()
    flattened_partner_hand = torch.stack([t.partner_hand for t in traj_batch]).flatten(0, 1).detach()
    flattened_is_all_pass_bid = torch.stack([t.is_all_pass_bid for t in traj_batch]).flatten(0, 1).detach()

    print("update_step: original shape", advantage.shape, "flattened row count", flattened_advantage.shape[0])

    epoch_metrics_list = []
    for i in range(config["update_epochs"]):
        time_1 = time.time()
        epoch_metrics = _update_epoch(flattened_advantage, flattened_value, flattened_target, flattened_action,
                    flattened_log_prob, flattened_obs, flattened_legal_action_mask, flattened_pcp, 
                    flattened_partner_hand, flattened_is_all_pass_bid)
        if epoch_metrics is not None:
            epoch_metrics_list.append(epoch_metrics)
        # util.log_time("_update_epoch", i, time_1)

    return runner_state, epoch_metrics_list
