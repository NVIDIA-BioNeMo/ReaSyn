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

import sys
sys.path.append('.')
import pathlib
import click
from reasyn.sampler.parallel import run_parallel_sampling
from reasyn.chem.mol import Molecule, read_mol_file


def _input_mols_option(p):
    return list(read_mol_file(p))


@click.command()
@click.option("--input", "-i", type=_input_mols_option, required=True)
@click.option("--output", "-o", type=click.Path(exists=False, path_type=pathlib.Path), required=True)
@click.option("--model_path", "-m", type=str, required=True)
@click.option("--search_width", type=int, default=4)
@click.option("--exhaustiveness", type=int, default=8)
@click.option("--num_gpus", type=int, default=-1)
@click.option("--num_workers_per_gpu", type=int, default=8)
@click.option("--task_qsize", type=int, default=0)
@click.option("--result_qsize", type=int, default=0)
@click.option("--time_limit", type=int, default=10000)
@click.option("--add_bb_path", type=str, default=None)
@click.option("--fpindex", type=str, default=None,
              help="Override config.chem.fpindex. Point at a packed nvmolkit index (.pkl) "
                   "for Tanimoto retrieval or a dense rdkit index for L1 retrieval.")
@click.option("--no_exact_break", is_flag=True)
@click.option("--num_cycles", type=int, default=1)
@click.option("--mols_to_filter", type=str, default=None)
@click.option("--filter_sim", type=float, default=0.8)
@click.option("--batch_mols", type=int, default=1,
              help="Number of target molecules to sample concurrently in one process via "
                   "batched inference (>1 enables the BatchedSampler path).")
@click.option("--max_batch_states", type=int, default=0,
              help="Cap on active states per decoder forward (0 = no cap). Chunks large "
                   "batches to bound GPU memory.")
@click.option("--no_kv_cache", is_flag=True,
              help="Disable the KV-cache decoder and rerun the full prefix through the model's "
                   "fp32 decoder every step (original decode path). --no_cuda_graph and "
                   "--decode_dtype then have no effect.")
@click.option("--no_cuda_graph", is_flag=True,
              help="Run the KV-cache decode eagerly instead of replaying captured CUDA graphs.")
@click.option("--decode_dtype", type=click.Choice(["bf16", "fp32"]), default="bf16",
              help="Precision of the KV-cache decoder's weight copy (logits are always fp32).")
@click.option("--no_smiles_repair", is_flag=True,
              help="Batched path only: send every RDKit-invalid building-block SMILES to the "
                   "edit-distance fallback instead of first repairing the ones the model "
                   "finished (emitted MOL_END) and retrieving them by fingerprint.")
@click.option("--keep_truncated_bbs", is_flag=True,
              help="Batched path only: retrieve a substitute for building blocks cut off by the "
                   "decoder context (no MOL_END) instead of aborting those states.")
@click.option("--edit_distance_cpu", is_flag=True,
              help="Run the edit-distance fallback for invalid SMILES as the original uncached "
                   "rapidfuzz scan on the CPU instead of on the GPU with a per-string cache.")
def main(
    input: list[Molecule],
    output: pathlib.Path,
    model_path: str,
    search_width: int,
    exhaustiveness: int,
    num_gpus: int,
    num_workers_per_gpu: int,
    task_qsize: int,
    result_qsize: int,
    time_limit: int,
    add_bb_path: str | None,
    fpindex: str | None,
    no_exact_break: bool,
    num_cycles: int,
    mols_to_filter: str,
    filter_sim: float,
    batch_mols: int,
    max_batch_states: int,
    no_kv_cache: bool,
    no_cuda_graph: bool,
    decode_dtype: str,
    no_smiles_repair: bool,
    keep_truncated_bbs: bool,
    edit_distance_cpu: bool,
):
    model_path = pathlib.Path(model_path)
    assert model_path.exists(), f"model_path does not exist"

    run_parallel_sampling(
        input=input,
        output=output,
        model_path=model_path,
        search_width=search_width,
        exhaustiveness=exhaustiveness,
        num_gpus=num_gpus,
        num_workers_per_gpu=num_workers_per_gpu,
        task_qsize=task_qsize,
        result_qsize=result_qsize,
        time_limit=time_limit,
        add_bb_path=add_bb_path,
        fpindex_path=fpindex,
        exact_break=not no_exact_break,
        num_cycles=num_cycles,
        mols_to_filter=_input_mols_option(mols_to_filter)
                       if mols_to_filter is not None else None,
        filter_sim=filter_sim,
        batch_mols=batch_mols,
        max_batch_states=max_batch_states,
        use_kv_cache=not no_kv_cache,
        use_cuda_graph=not no_cuda_graph,
        decode_dtype=decode_dtype,
        repair_smiles=not no_smiles_repair,
        abort_truncated=not keep_truncated_bbs,
        edit_distance_cpu=edit_distance_cpu,
    )


if __name__ == "__main__":
    main()
