"""
Single-experiment training recipe runner.

Usage:
    python train_recipe.py --model {model_name} --model_size {low|medium|high} --batch_size {batch_size} --fixed_epochs {fixed_epochs} --max_epochs {max_epochs} --learning_rate {learning_rate}
"""
from __future__ import annotations

import argparse
import copy
import os
from datetime import datetime
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model_backbones.bert4rec_backbone import BERT4RecModel
from model_backbones.lstm_backbone import LSTMModel
from model_backbones.mf_backbone import MFModel
from model_backbones.rnn_backbone import RNNModel
from model_backbones.sasrec_backbone import SASRecModel
from train import load_config, load_train_policy, train_model

OUTPUT_DIR = 'outputs'
OUTPUT_IMG_DIR = os.path.join(OUTPUT_DIR, 'output_imgs')
REPORT_DIR = os.path.join(OUTPUT_DIR, 'reports')

MODEL_NAMES = ['MF', 'RNN', 'LSTM', 'SASRec', 'BERT4Rec']
SIZE_TARGETS = {
    'low': 4_000_000,
    'medium': 8_000_000,
    'high': 16_000_000,
}
ENTITY_COUNTS = {
    'n_users': 200_948,
    'n_movies': 87_585,
}
DEFAULT_SEQUENCE_SETTINGS = {
    'RNN': {'seq_length': 10, 'dropout': 0.15},
    'LSTM': {'seq_length': 10, 'dropout': 0.15},
    'SASRec': {'max_seq_length': 16, 'dropout': 0.15},
    'BERT4Rec': {'max_seq_length': 16, 'dropout': 0.15},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run one parameter-budgeted training experiment.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--model',
        dest='model_name',
        required=True,
        choices=MODEL_NAMES,
        help='Backbone to train.',
    )
    parser.add_argument(
        '--model_size',
        dest='size_label',
        required=True,
        choices=sorted(SIZE_TARGETS.keys()),
        help='Target parameter budget: low~4M, medium~8M, high~16M.',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        required=True,
        help='Mini-batch size for the training run.',
    )
    parser.add_argument(
        '--fixed_epochs',
        type=int,
        required=True,
        help='Number of fixed warm-up epochs before adaptive continuation starts.',
    )
    parser.add_argument(
        '--max_epochs',
        type=int,
        required=True,
        help='Safety cap for the total number of training epochs.',
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        required=True,
        help='Learning rate for this run. For MF it maps to mf_learning_rate; for neural models it maps to learning_rate.',
    )
    return parser.parse_args()


def count_trainable_parameters(model) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def estimate_model_parameters(
    model_name: str,
    model_config: Dict,
    n_users: int,
    n_movies: int,
) -> int:
    if model_name == 'MF':
        model = MFModel(
            n_users=n_users,
            n_movies=n_movies,
            latent_dim=model_config['latent_dim'],
        )
    elif model_name == 'RNN':
        model = RNNModel(
            n_movies=n_movies,
            embedding_dim=model_config['RNN']['embedding_dim'],
            hidden_size=model_config['RNN']['hidden_size'],
            num_layers=model_config['RNN']['num_layers'],
            dropout=model_config['RNN']['dropout'],
        )
    elif model_name == 'LSTM':
        model = LSTMModel(
            n_movies=n_movies,
            embedding_dim=model_config['LSTM']['embedding_dim'],
            hidden_size=model_config['LSTM']['hidden_size'],
            num_layers=model_config['LSTM']['num_layers'],
            dropout=model_config['LSTM']['dropout'],
        )
    elif model_name == 'SASRec':
        model = SASRecModel(
            n_movies=n_movies,
            embedding_dim=model_config['SASRec']['embedding_dim'],
            num_heads=model_config['SASRec']['num_heads'],
            num_layers=model_config['SASRec']['num_layers'],
            dropout=model_config['SASRec']['dropout'],
            max_seq_length=model_config['SASRec']['max_seq_length'],
        )
    elif model_name == 'BERT4Rec':
        model = BERT4RecModel(
            n_movies=n_movies,
            embedding_dim=model_config['BERT4Rec']['embedding_dim'],
            num_heads=model_config['BERT4Rec']['num_heads'],
            num_layers=model_config['BERT4Rec']['num_layers'],
            dropout=model_config['BERT4Rec']['dropout'],
            max_seq_length=model_config['BERT4Rec']['max_seq_length'],
        )
    else:
        raise ValueError(f'Unsupported model: {model_name}')

    return count_trainable_parameters(model)


def _candidate_configs(model_name: str) -> Iterable[Dict]:
    if model_name == 'MF':
        for latent_dim in range(8, 97):
            yield {'latent_dim': latent_dim}
        return

    if model_name in ['RNN', 'LSTM']:
        embedding_dims = [32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192]
        hidden_sizes = [64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
        for embedding_dim in embedding_dims:
            for hidden_size in hidden_sizes:
                yield {
                    'embedding_dim': embedding_dim,
                    'hidden_size': hidden_size,
                    'num_layers': 1,
                    'dropout': DEFAULT_SEQUENCE_SETTINGS[model_name]['dropout'],
                    'seq_length': DEFAULT_SEQUENCE_SETTINGS[model_name]['seq_length'],
                }
        return

    embedding_dims = [32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192]
    head_options = [4, 8]
    for embedding_dim in embedding_dims:
        for num_heads in head_options:
            if embedding_dim % num_heads != 0:
                continue
            yield {
                'embedding_dim': embedding_dim,
                'num_heads': num_heads,
                'num_layers': 1,
                'dropout': DEFAULT_SEQUENCE_SETTINGS[model_name]['dropout'],
                'max_seq_length': DEFAULT_SEQUENCE_SETTINGS[model_name]['max_seq_length'],
            }


def _config_compute_penalty(model_name: str, candidate: Dict) -> int:
    if model_name == 'MF':
        return int(candidate['latent_dim'])
    if model_name in ['RNN', 'LSTM']:
        return int(candidate['embedding_dim'] * candidate['hidden_size'] * candidate['num_layers'] * candidate['seq_length'])
    return int(candidate['embedding_dim'] * candidate['num_layers'] * candidate['max_seq_length'] * candidate['num_heads'])


def select_model_budget_config(
    base_config: Dict,
    model_name: str,
    size_label: str,
    n_users: int,
    n_movies: int,
) -> Tuple[Dict, int]:
    target_params = SIZE_TARGETS[size_label]
    best_config = None
    best_param_count = 0
    best_score = None

    for candidate in _candidate_configs(model_name):
        config = copy.deepcopy(base_config)
        config['model_name'] = model_name
        if model_name == 'MF':
            config['latent_dim'] = candidate['latent_dim']
        else:
            config[model_name].update(candidate)

        param_count = estimate_model_parameters(
            model_name=model_name,
            model_config=config,
            n_users=n_users,
            n_movies=n_movies,
        )
        score = (
            abs(param_count - target_params),
            _config_compute_penalty(model_name, candidate),
            param_count,
        )
        if best_score is None or score < best_score:
            best_score = score
            best_config = config
            best_param_count = param_count

    if best_config is None:
        raise RuntimeError(f'Failed to build a parameter-budgeted config for {model_name}.')
    return best_config, best_param_count


def build_policy(
    base_policy: Dict,
    model_name: str,
    batch_size: int,
    fixed_epochs: int,
    max_epochs: int,
    learning_rate: float,
) -> Dict:
    policy = copy.deepcopy(base_policy)
    policy.update({
        'small_dataset': False,
        'adaptive_stage_training': True,
        'fixed_epochs': fixed_epochs,
        'stage_epochs': 3,
        'adaptive_ratio': 0.9,
        'min_delta': 0.0015,
        'max_epochs': max_epochs,
        'batch_size': batch_size,
    })

    if model_name == 'MF':
        policy.update({
            'mf_iterations': fixed_epochs,
            'mf_learning_rate': learning_rate,
            'mf_regularization': 0.01,
        })
    else:
        policy.update({
            'epochs': fixed_epochs,
            'learning_rate': learning_rate,
            'weight_decay': 0.00005,
        })

    return policy


def format_float_for_name(value: float) -> str:
    text = f'{value:.8f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')


def make_run_label(
    model_name: str,
    size_label: str,
    batch_size: int,
    fixed_epochs: int,
    max_epochs: int,
    learning_rate: float,
) -> str:
    lr_label = format_float_for_name(learning_rate)
    return f'{model_name}_{size_label}_{batch_size}_fe{fixed_epochs}_me{max_epochs}_lr{lr_label}'


def plot_loss_for_run(run_label: str, loss_history, output_path: str):
    epoch_indices = list(range(1, len(loss_history) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(epoch_indices, loss_history, color='#4c72b0')
    axes[0].set_title(f'{run_label} Loss (Bar)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')

    axes[1].plot(epoch_indices, loss_history, marker='o', linewidth=2, color='#dd8452')
    axes[1].set_title(f'{run_label} Loss (Line)')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_report(
    report_path: str,
    run_label: str,
    target_params: int,
    estimated_params: int,
    config: Dict,
    policy: Dict,
    run_result: Dict,
):
    lines = [
        'Experiment Report',
        '=' * 80,
        f'Generated At: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'Run Label: {run_label}',
        f'Target Parameters: {target_params}',
        f'Estimated Trainable Parameters: {estimated_params}',
        '',
        'Configuration:',
        str(config),
        '',
        'Training Policy:',
        str(policy),
        '',
        'Results:',
        f"Saved Model Path: {run_result['model_path']}",
        f"Training Time (seconds): {run_result['training_time_seconds']:.2f}",
        f"Epochs Trained: {run_result['results']['epochs_trained']}",
        f"Stopping Reason: {run_result['results'].get('stopping_reason', 'n/a')}",
        f"Final Loss: {run_result['results']['final_loss']:.6f}",
        f"HitRate@10: {run_result['evaluation']['hit_rate_at_10']:.6f}",
        f"Recall@10: {run_result['evaluation']['recall_at_10']:.6f}",
        f"NDCG@10: {run_result['evaluation']['ndcg_at_10']:.6f}",
        f"MRR@10: {run_result['evaluation']['mrr_at_10']:.6f}",
        f"SampledAUC: {run_result['evaluation']['sampled_auc']:.6f}",
        f"Evaluated Cases: {run_result['evaluation']['evaluated_cases']}",
        "Loss History: " + ', '.join(f'{value:.6f}' for value in run_result['results']['loss_history']),
    ]
    with open(report_path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines))


def main():
    args = parse_args()

    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model_name = args.model_name
    size_label = args.size_label
    batch_size = int(args.batch_size)
    fixed_epochs = int(args.fixed_epochs)
    max_epochs = int(args.max_epochs)
    learning_rate = float(args.learning_rate)
    run_label = make_run_label(
        model_name=model_name,
        size_label=size_label,
        batch_size=batch_size,
        fixed_epochs=fixed_epochs,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
    )

    base_config = load_config()
    base_policy = load_train_policy()
    n_users = ENTITY_COUNTS['n_users']
    n_movies = ENTITY_COUNTS['n_movies']

    experiment_config, estimated_params = select_model_budget_config(
        base_config=base_config,
        model_name=model_name,
        size_label=size_label,
        n_users=n_users,
        n_movies=n_movies,
    )
    experiment_policy = build_policy(
        base_policy=base_policy,
        model_name=model_name,
        batch_size=batch_size,
        fixed_epochs=fixed_epochs,
        max_epochs=max_epochs,
        learning_rate=learning_rate,
    )

    target_params = SIZE_TARGETS[size_label]
    print(f'Running experiment: {run_label}')
    print(f'Approximate entity counts -> users: {n_users}, movies: {n_movies}')
    print(f'Target parameters: {target_params:,}')
    print(f'Estimated trainable parameters: {estimated_params:,}')
    print(
        f'Overrides -> batch_size: {batch_size}, fixed_epochs: {fixed_epochs}, '
        f'max_epochs: {max_epochs}, learning_rate: {learning_rate}'
    )

    run_result = train_model(
        model_name=model_name,
        custom_config=experiment_config,
        custom_policy=experiment_policy,
        model_filename_override=run_label,
    )

    loss_plot_path = os.path.join(OUTPUT_IMG_DIR, f'{run_label}_loss.png')
    plot_loss_for_run(run_label, run_result['results']['loss_history'], loss_plot_path)

    report_path = os.path.join(REPORT_DIR, f'{run_label}_report.txt')
    write_report(
        report_path=report_path,
        run_label=run_label,
        target_params=target_params,
        estimated_params=estimated_params,
        config=experiment_config,
        policy=experiment_policy,
        run_result=run_result,
    )

    print(f'Loss plot saved to: {loss_plot_path}')
    print(f'Report saved to: {report_path}')


if __name__ == '__main__':
    main()
