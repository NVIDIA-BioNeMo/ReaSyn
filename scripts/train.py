# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training entry point with indexed online data generation enabled."""

import os
import sys
from pathlib import Path

# Shared cluster virtualenvs can be editable installs from another worktree.
# Prefer the checkout that owns this entry point.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import click
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import callbacks, loggers, strategies

from reasyn.trainer.wrapper import Wrapper
from reasyn.data.dataset import ProjectionDataModule

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("medium")


def _create_data_module(
    data_module_class,
    config,
    batch_size: int,
    num_workers: int,
):
    """Instantiate the selected DataModule with indexed generation enabled."""

    return data_module_class(
        config,
        batch_size=batch_size,
        num_workers=num_workers,
        **config.data,
    )


@click.command()
@click.option("--config_path", "-c", type=str, default="configs/train_ar.yml")
@click.option("--exp_name", "-n", type=str, default="debug")
@click.option("--seed", type=int, default=42)
@click.option("--batch-size", "-b", type=int, default=64)
@click.option("--num-workers", type=int, default=8)
@click.option(
    "--precision",
    type=click.Choice(("32-true", "16-mixed", "bf16-mixed")),
    default="bf16-mixed",
    show_default=True,
    help="Lightning training precision.",
)
@click.option(
    "--torch-compile-mode",
    type=click.Choice(("none", "default", "max-autotune-no-cudagraphs")),
    default="default",
    show_default=True,
    help="Compile the trainable ReaSyn module with TorchInductor.",
)
@click.option(
    "--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", 1))
)
@click.option("--num-sanity-val-steps", type=int, default=0)
@click.option(
    "--log-every-n-steps",
    type=click.IntRange(min=1),
    default=50,
    show_default=True,
    help="Lightning Trainer.log_every_n_steps.",
)
@click.option(
    "--log-dir",
    type=click.Path(dir_okay=True, file_okay=False),
    default="./logs",
)
def main(
    config_path: str,
    exp_name: str,
    seed: int,
    batch_size: int,
    num_workers: int,
    precision: str,
    torch_compile_mode: str,
    num_nodes: int,
    num_sanity_val_steps: int,
    log_every_n_steps: int,
    log_dir: str,
):
    os.makedirs(log_dir, exist_ok=True)
    pl.seed_everything(seed)

    config = OmegaConf.load(config_path)
    os.environ["WANDB_RUN_ID"] = exp_name

    resume = None
    logger = loggers.WandbLogger(
        project="reasyn", name=exp_name, save_dir=log_dir
    )
    save_dir = os.path.join(
        logger.save_dir, logger.name, logger._name, "checkpoints"
    )
    if os.path.exists(save_dir):
        filenames = os.listdir(save_dir)
        if filenames:
            last_filename = sorted(
                filenames, key=lambda filename: int(filename[5:-5])
            )[-1]
            resume = os.path.join(save_dir, last_filename)

    model = Wrapper(config=config)
    if torch_compile_mode != "none":
        # Packed attention has a data-dependent sequence length. Capture the
        # scalar length and boolean-index output instead of breaking the graph.
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        model.model = torch.compile(
            model.model,
            mode=None if torch_compile_mode == "default" else torch_compile_mode,
        )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=-1,
        num_nodes=num_nodes,
        strategy=strategies.DDPStrategy(static_graph=True),
        precision=precision,
        num_sanity_val_steps=num_sanity_val_steps,
        gradient_clip_val=config.train.max_grad_norm,
        log_every_n_steps=log_every_n_steps,
        max_steps=config.train.max_iters,
        callbacks=[
            callbacks.ModelCheckpoint(save_top_k=-1, filename="{step}"),
            callbacks.LearningRateMonitor(logging_interval="step"),
        ],
        logger=logger if exp_name != "debug" else None,
        val_check_interval=config.train.val_freq,
        limit_val_batches=4,
    )

    datamodule = _create_data_module(
        ProjectionDataModule,
        config=config,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    trainer.fit(model, datamodule=datamodule, ckpt_path=resume)


if __name__ == "__main__":
    main()
