import torch
import torch.nn as nn
import numpy as np
import os
import time
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from replay_buffer.gae_replay_buffer import GaeSampleMemory
from replay_buffer.replay_buffer import ReplayMemory
from abc import ABC, abstractmethod


class PPOBaseAgent(ABC):

    def __init__(self, config):
        self.gpu = config["gpu"]
        self.device = torch.device(
            "cuda" if self.gpu and torch.cuda.is_available() else "cpu")
        self.total_time_step = 0
        self.training_steps = int(config["training_steps"])
        self.update_sample_count = int(config["update_sample_count"])
        self.discount_factor_gamma = config["discount_factor_gamma"]
        self.discount_factor_lambda = config["discount_factor_lambda"]
        self.clip_epsilon = config["clip_epsilon"]
        self.max_gradient_norm = config["max_gradient_norm"]
        self.batch_size = int(config["batch_size"])
        self.value_coefficient = config["value_coefficient"]
        self.entropy_coefficient = config["entropy_coefficient"]
        self.entropy_coefficient_end = config["entropy_coefficient_end"]
        self.eval_interval = config["eval_interval"]
        self.eval_episode = config["eval_episode"]
        self.env_id = config["env_id"]
        self.width = config["width"]
        self.height = config["height"]
        self.eval_video = config.get("eval_video", False)
        self.seed = config["seed"]

        self.gae_replay_buffer = GaeSampleMemory({
            "horizon": config["horizon"],
            "use_return_as_advantage": False,
            "agent_count": 1,
        })

        self.writer = SummaryWriter(config["logdir"])

    @abstractmethod
    def decide_agent_actions(self, observation):
        # add batch dimension in observation
        # get action, value, logp from net

        return NotImplementedError

    @abstractmethod
    def update(self):
        # sample a minibatch of transitions
        batches = self.gae_replay_buffer.extract_batch(
            self.discount_factor_gamma, self.discount_factor_lambda)
        # calculate the loss and update the behavior network

        return NotImplementedError

    def train(self):
        best_score = 0
        episode_idx = 0
        while self.total_time_step <= self.training_steps:
            observation, info = self.env.reset()
            episode_reward = 0
            episode_len = 0
            episode_idx += 1
            while not self.eval_video:
                ### TODO ###
                # get action from net and get next information from env
                action, value, logp_pi = self.decide_agent_actions(observation)
                next_observation, reward, terminate, truncate, info = self.env.step(
                    action.item())
                reward = max(-1.0, reward)

                # observation must be dict before storing into gae_replay_buffer
                # dimension of reward, value, logp_pi, done must be the same
                obs = {}
                obs["observation_2d"] = np.asarray(observation,
                                                   dtype=np.float32)
                self.gae_replay_buffer.append(
                    0,
                    {
                        ### TODO ###
                        # store the transition into gae_replay_buffer
                        "observation": obs,
                        "action": action,
                        "reward": reward,
                        "value": value,
                        "logp_pi": logp_pi,
                        "done": terminate or truncate
                    })

                if len(self.gae_replay_buffer) >= self.update_sample_count:
                    self.update()
                    self.gae_replay_buffer.clear_buffer()

                episode_reward += reward
                episode_len += 1

                if terminate or truncate:
                    self.writer.add_scalar('Train/Episode Reward',
                                           episode_reward,
                                           self.total_time_step)
                    self.writer.add_scalar('Train/Episode Len', episode_len,
                                           self.total_time_step)
                    print(
                        f"[{len(self.gae_replay_buffer)}/{self.update_sample_count}][{self.total_time_step}/{self.training_steps}]  episode: {episode_idx}  episode reward: {episode_reward}  episode len: {episode_len}"
                    )
                    break

                observation = next_observation
                self.total_time_step += 1

            if episode_idx % self.eval_interval == 0:
                # save model checkpoint
                avg_score = self.evaluate()
                self.save(os.path.join(self.writer.log_dir, f"model_last.pth"))
                if best_score < avg_score:
                    best_score = avg_score
                    self.save(
                        os.path.join(self.writer.log_dir, f"model_best.pth"))
                self.writer.add_scalar('Evaluate/Episode Reward', avg_score,
                                       self.total_time_step)

                if self.eval_video:
                    self.test_env.close()
                    break

    def evaluate(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        if self.seed is not None:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        print("==============================================")
        print("Evaluating...")
        all_rewards = []
        for i in range(self.eval_episode):
            self.test_env.action_space.seed(self.seed)
            self.test_env.observation_space.seed(self.seed)
            observation, info = self.test_env.reset(seed=self.seed)
            total_reward = 0
            while True:
                if self.eval_video:
                    self.test_env.render()
                action, _, _ = self.decide_agent_actions(observation,
                                                         eval=True)
                next_observation, reward, terminate, truncate, info = self.test_env.step(
                    action.item())
                total_reward += reward
                if terminate or truncate:
                    print(f"episode {i+1} reward: {total_reward}")
                    all_rewards.append(total_reward)
                    break

                observation = next_observation

        avg = sum(all_rewards) / self.eval_episode
        print(f"average score: {avg}")
        print("==============================================")
        return avg

    # save model
    def save(self, save_path):
        torch.save(self.net.state_dict(), save_path)

    # load model
    def load(self, load_path):
        self.net.load_state_dict(torch.load(load_path))

    # load model weights and evaluate
    def load_and_evaluate(self, load_path):
        self.load(load_path)
        self.evaluate()
