import pathlib as Path
import argparse

from ppo_agent_atari import AtariPPOAgent

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true', help='use gpu or not')
    parser.add_argument('--training_steps',
                        type=int,
                        default=1e8,
                        help='total training steps')
    parser.add_argument('--update_sample_count',
                        type=int,
                        default=10000,
                        help='the number of samples for each update')
    parser.add_argument('--discount_factor_gamma',
                        type=float,
                        default=0.99,
                        help='discount factor gamma')
    parser.add_argument('--discount_factor_lambda',
                        type=float,
                        default=0.95,
                        help='discount factor lambda')
    parser.add_argument('--clip_epsilon',
                        type=float,
                        default=0.2,
                        help='clipping epsilon for surrogate objective')
    parser.add_argument('--max_gradient_norm',
                        type=float,
                        default=0.5,
                        help='max gradient norm for clipping')
    parser.add_argument('--batch_size',
                        type=int,
                        default=128,
                        help='batch size for each ppo update')
    parser.add_argument('--logdir',
                        type=str,
                        default='log/Enduro_release/',
                        help='directory to save logs and models')
    parser.add_argument('--update_ppo_epoch',
                        type=int,
                        default=3,
                        help='the number of ppo update epochs')
    parser.add_argument('--learning_rate',
                        type=float,
                        default=2.5e-4,
                        help='learning rate')
    parser.add_argument('--value_coefficient',
                        type=float,
                        default=0.5,
                        help='value loss coefficient')
    parser.add_argument('--entropy_coefficient',
                        type=float,
                        default=0.01,
                        help='entropy loss coefficient')
    parser.add_argument('--entropy_coefficient_end',
                        type=float,
                        default=0.0,
                        help='at the end of entropy loss coefficient')
    parser.add_argument('--horizon',
                        type=int,
                        default=128,
                        help='horizon for each trajectory')
    parser.add_argument('--env_id',
                        type=str,
                        default='ALE/Enduro-v5',
                        help='environment id')
    parser.add_argument('--eval_interval',
                        type=int,
                        default=100,
                        help='evaluation interval (episode)')
    parser.add_argument('--eval_episode',
                        type=int,
                        default=3,
                        help='the number of episodes for evaluation')
    parser.add_argument('--seed', type=int, help='random seed')
    parser.add_argument('--nFramePerState',
                        type=int,
                        default=4,
                        help='stack number of frames into state')
    parser.add_argument('--frameskip',
                        type=int,
                        default=4,
                        help='number of frames to skip')
    parser.add_argument('--width',
                        type=int,
                        default=84,
                        help='stack number of frames into state')
    parser.add_argument('--height',
                        type=int,
                        default=84,
                        help='stack number of frames into state')
    parser.add_argument('--eval_video',
                        action='store_true',
                        help='save evaluation video')
    parser.add_argument('--ckpt', type=str, help='directory to load model')
    args = parser.parse_args()

    config = vars(args)
    agent = AtariPPOAgent(config)
    agent.train()
