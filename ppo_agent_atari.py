import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.gae_replay_buffer import GaeSampleMemory
from base_agent import PPOBaseAgent
from models.atari_model import AtariNet
import gymnasium as gym
from gymnasium.wrappers import FrameStackObservation, AtariPreprocessing
import ale_py

gym.register_envs(ale_py)


class AtariPPOAgent(PPOBaseAgent):

    def __init__(self, config):
        super(AtariPPOAgent, self).__init__(config)
        self.nFramePerState = config["nFramePerState"]
        self.frameskip = config["frameskip"]
        ### TODO ###
        # initialize env
        self.env = gym.make(self.env_id, frameskip=1, render_mode=None)
        self.env = AtariPreprocessing(self.env,
                                      frame_skip=self.frameskip,
                                      grayscale_obs=True,
                                      screen_size=(self.width, self.height))
        self.env = FrameStackObservation(self.env,
                                         stack_size=self.nFramePerState)

        ### TODO ###
        # initialize test_env
        self.test_env = gym.make(
            self.env_id,
            frameskip=1,
            render_mode="rgb_array" if self.eval_video else None)
        self.test_env = AtariPreprocessing(self.test_env,
                                           frame_skip=self.frameskip,
                                           grayscale_obs=True,
                                           screen_size=(self.width,
                                                        self.height))
        self.test_env = FrameStackObservation(self.test_env,
                                              stack_size=self.nFramePerState)
        if self.eval_video:
            self.test_env = gym.wrappers.RecordVideo(
                self.test_env,
                config["logdir"],
                episode_trigger=lambda x: True)

        self.net = AtariNet(self.env.action_space.n, self.nFramePerState)
        self.net.to(self.device)
        self.ckpt = config["ckpt"]
        if self.ckpt != None:
            self.net.load_state_dict(
                torch.load(self.ckpt, map_location=self.device))

        self.lr = config["learning_rate"]
        self.update_count = config["update_ppo_epoch"]
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optim,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=self.training_steps // self.update_sample_count)

    def decide_agent_actions(self, observation, eval=False):
        ### TODO ###
        # add batch dimension in observation
        observation = torch.from_numpy(np.expand_dims(observation, axis=0))
        observation = observation.to(self.device, dtype=torch.float32)
        # get action, value, logp from net

        action_logprob = None
        value = None
        if eval:
            with torch.no_grad():
                action, value, action_logprob, _ = self.net(observation,
                                                            eval=True)
        else:
            action, value, action_logprob, _ = self.net(observation)

            action = action.squeeze(0).detach().cpu().numpy()
            action_logprob = action_logprob.squeeze(0).detach().cpu().numpy()
            value = value.squeeze(0).detach().cpu().numpy()

        return action, value, action_logprob

    def update(self):
        loss_counter = 0.0001
        total_surrogate_loss = 0
        total_v_loss = 0
        total_entropy = 0
        total_loss = 0

        progress = self.total_time_step / (self.training_steps + 0.0001)
        ent_coef = self.linear_schedule(self.entropy_coefficient,
                                        self.entropy_coefficient_end, progress)

        batches = self.gae_replay_buffer.extract_batch(
            self.discount_factor_gamma, self.discount_factor_lambda)
        sample_count = len(batches["action"])
        batch_index = np.random.permutation(sample_count)

        observation_batch = {}
        for key in batches["observation"]:
            observation_batch[key] = batches["observation"][key][batch_index]
        action_batch = batches["action"][batch_index]
        return_batch = batches["return"][batch_index]
        adv_batch = batches["adv"][batch_index]
        v_batch = batches["value"][batch_index]
        logp_pi_batch = batches["logp_pi"][batch_index]

        for _ in range(self.update_count):
            for start in range(0, sample_count, self.batch_size):
                ob_train_batch = {}
                for key in observation_batch:
                    ob_train_batch[key] = observation_batch[key][start:start +
                                                                 self.
                                                                 batch_size]
                ac_train_batch = action_batch[start:start + self.batch_size]
                return_train_batch = return_batch[start:start +
                                                  self.batch_size]
                adv_train_batch = adv_batch[start:start + self.batch_size]
                v_train_batch = v_batch[start:start + self.batch_size]
                logp_pi_train_batch = logp_pi_batch[start:start +
                                                    self.batch_size]

                ob_train_batch = torch.from_numpy(
                    ob_train_batch["observation_2d"])
                ob_train_batch = ob_train_batch.to(self.device,
                                                   dtype=torch.float32)
                ac_train_batch = torch.from_numpy(ac_train_batch)
                ac_train_batch = ac_train_batch.to(self.device,
                                                   dtype=torch.long)
                adv_train_batch = torch.from_numpy(adv_train_batch)
                adv_train_batch = adv_train_batch.to(self.device,
                                                     dtype=torch.float32)
                v_train_batch = torch.from_numpy(v_train_batch)
                v_train_batch = v_train_batch.to(self.device,
                                                 dtype=torch.float32)
                logp_pi_train_batch = torch.from_numpy(logp_pi_train_batch)
                logp_pi_train_batch = logp_pi_train_batch.to(
                    self.device, dtype=torch.float32)
                return_train_batch = torch.from_numpy(return_train_batch)
                return_train_batch = return_train_batch.to(self.device,
                                                           dtype=torch.float32)

                ### TODO ###
                # calculate loss and update network
                _, value, action_logprob, entropy = self.net(ob_train_batch,
                                                             a=ac_train_batch)

                # calculate policy loss
                ratio = torch.exp(action_logprob - logp_pi_train_batch)
                surrogate_loss = torch.min(
                    ratio * adv_train_batch,
                    torch.clamp(ratio, 1 - self.clip_epsilon, 1 +
                                self.clip_epsilon) * adv_train_batch).mean()

                # calculate value loss
                v_clip_eps = 0.2
                v_clipped = v_train_batch + (value - v_train_batch).clamp(
                    -v_clip_eps, v_clip_eps)
                v_loss_unclipped = (value - return_train_batch).pow(2)
                v_loss_clipped = (v_clipped - return_train_batch).pow(2)
                v_loss = torch.max(v_loss_unclipped, v_loss_clipped).mean()

                # calculate total loss
                loss = -surrogate_loss + self.value_coefficient * v_loss - ent_coef * entropy

                # update network
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(),
                                         self.max_gradient_norm)
                self.optim.step()

                total_surrogate_loss += surrogate_loss.item()
                total_v_loss += v_loss.item()
                total_entropy += entropy.item()
                total_loss += loss.item()
                loss_counter += 1

        self.scheduler.step()

        self.writer.add_scalar('PPO/Loss', total_loss / loss_counter,
                               self.total_time_step)
        self.writer.add_scalar('PPO/Surrogate Loss',
                               total_surrogate_loss / loss_counter,
                               self.total_time_step)
        self.writer.add_scalar('PPO/Value Loss', total_v_loss / loss_counter,
                               self.total_time_step)
        self.writer.add_scalar('PPO/Entropy', total_entropy / loss_counter,
                               self.total_time_step)
        print(f"Loss: {total_loss / loss_counter}\
            \tSurrogate Loss: {total_surrogate_loss / loss_counter}\
            \tValue Loss: {total_v_loss / loss_counter}\
            \tEntropy: {total_entropy / loss_counter}\
            ")

    def linear_schedule(self, start: float, end: float,
                        progress: float) -> float:
        # progress ∈ [0,1]，0 表示訓練開始、1 表示結束
        return start + (end - start) * progress
