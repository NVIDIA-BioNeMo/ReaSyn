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

import multiprocessing as mp
mp.set_start_method('spawn', force=True)
import os
import pathlib
import resource
import subprocess
from multiprocessing import synchronize as sync
from typing import TypeAlias
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from reasyn.chem.fpindex import FingerprintIndex
from reasyn.chem.matrix import ReactantReactionMatrix
from reasyn.chem.mol import Molecule
from reasyn.models.reasyn import ReaSyn
from reasyn.utils.sample_utils import TimeLimit
from reasyn.sampler.sampler import Sampler
from reasyn.sampler.sampler_batched import BatchedSampler

import warnings
warnings.filterwarnings('ignore')


TaskQueueType: TypeAlias = "mp.JoinableQueue[Molecule | None]"
ResultQueueType: TypeAlias = "mp.Queue[tuple[Molecule, pd.DataFrame]]"


class Worker(mp.Process):
    def __init__(
        self,
        model_path: pathlib.Path | list[pathlib.Path],
        task_queue: TaskQueueType,
        result_queue: ResultQueueType,
        gpu_id: str,
        gpu_lock: sync.Lock,
        sampler_opt: dict | None = None,
        max_evolve_steps: int = 8,
        max_results: int = 100,
        time_limit: int = 1000,
        add_bb_path: str = None,
        fpindex_path: str = None,
        verbose=True,
        exact_break=True,
        num_cycles: int = 1,
        mols_to_filter = None,
        filter_sim: float = 0.8,
        stats_queue=None,
        max_batch_states: int = 0,
        use_kv_cache: bool = True,
        use_cuda_graph: bool = True,
        decode_dtype: str = "bf16",
        repair_smiles: bool = True,
        abort_truncated: bool = True,
        edit_distance_cpu: bool = False,
    ):
        super().__init__()
        self._model_path = model_path
        self._task_queue = task_queue
        self._result_queue = result_queue
        self._stats_queue = stats_queue
        self._gpu_id = gpu_id
        self._gpu_lock = gpu_lock

        self._sampler_opt = sampler_opt or {}
        self._sampler_opt['exact_break'] = exact_break
        self._max_evolve_steps = max_evolve_steps
        self._max_results = max_results
        self._time_limit = time_limit
        self.add_bb_path = add_bb_path
        self.fpindex_path = fpindex_path
        self.verbose = verbose
        self.num_cycles = num_cycles
        self.mols_to_filter = mols_to_filter
        self.filter_sim = filter_sim
        self.max_batch_states = max_batch_states
        self.use_kv_cache = use_kv_cache
        self.use_cuda_graph = use_cuda_graph
        self.decode_dtype = decode_dtype
        self.repair_smiles = repair_smiles
        self.abort_truncated = abort_truncated
        self.edit_distance_cpu = edit_distance_cpu

    def _report_memory(self, dev: torch.device, gpu_dev_used_peak: int) -> None:
        """Push this worker's peak memory to the stats queue (model-only footprint).

        GPU is measured via torch: ``max_memory_{allocated,reserved}`` are this process's
        peak caching-allocator usage; ``mem_get_info`` gives the whole-device used bytes
        (all workers on this GPU + CUDA contexts). CPU is ``ru_maxrss`` = this process's
        peak resident set (KB on Linux), i.e. just this worker, not the whole system.
        """
        if self._stats_queue is None:
            return
        try:
            free_b, total_b = torch.cuda.mem_get_info(dev)
            gpu_dev_used_peak = max(gpu_dev_used_peak, total_b - free_b)
            self._stats_queue.put({
                "gpu_id": self._gpu_id,
                "pid": os.getpid(),
                "cpu_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "gpu_alloc": int(torch.cuda.max_memory_allocated(dev)),
                "gpu_reserved": int(torch.cuda.max_memory_reserved(dev)),
                "gpu_dev_used": int(gpu_dev_used_peak),
            })
        except Exception as e:  # never let measurement break sampling
            print(f"[mem] worker gpu{self._gpu_id} failed to report memory: {e}")

    def run(self) -> None:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
        # Make this worker's GPU the current device. CUDA graph capture/replay (and any
        # device-less torch.cuda call) uses the current device, which otherwise stays cuda:0.
        torch.cuda.set_device(int(self._gpu_id))
        
        ckpt = torch.load(self._model_path, map_location="cpu")
        config = OmegaConf.create(ckpt["hyper_parameters"]["config"])
        model = ReaSyn(config.model).to(f"cuda:{self._gpu_id}")
        if list(ckpt["state_dict"].keys())[0].startswith('model._orig_mod'):
            model.load_state_dict({k[16:]: v for k, v in ckpt["state_dict"].items()})
        else:   # for models trained w/o torchcompile
            model.load_state_dict({k[6:]: v for k, v in ckpt["state_dict"].items()})
        model.eval()
        if hasattr(model, "set_decode_options"):
            model.set_decode_options(
                use_kv_cache=self.use_kv_cache,
                use_cuda_graph=self.use_cuda_graph,
                decode_dtype=self.decode_dtype,
            )
        self._model = model

        if self.fpindex_path is not None:
            self._fpindex: FingerprintIndex = torch.load(self.fpindex_path, weights_only=False)
        else:
            self._fpindex: FingerprintIndex = torch.load(config.chem.fpindex, weights_only=False)
        self._rxn_matrix: ReactantReactionMatrix = torch.load(config.chem.rxn_matrix, weights_only=False)
        self._fpindex.retrieval_device = torch.device(f"cuda:{self._gpu_id}")
        self._fpindex.edit_distance_on_gpu = not self.edit_distance_cpu
        
        if self.add_bb_path:
            _fpindex_add = torch.load(self.add_bb_path, weights_only=False)
            num_orig_bb = len(self._fpindex._molecules)
            self._fpindex.extend(_fpindex_add)
            if self.verbose:
                print(f'BB expanded: {num_orig_bb} -> {len(self._fpindex._molecules)}')
        
        _dev = torch.device(f"cuda:{self._gpu_id}")
        _gpu_dev_used_peak = 0  # whole-device peak (workers share this GPU), sampled via mem_get_info

        while True:
            next_task = self._task_queue.get()
            if next_task is None:
                self._report_memory(_dev, _gpu_dev_used_peak)  # report peaks before exiting
                self._task_queue.task_done()
                break
            try:
                if isinstance(next_task, list):
                    results = self.process_batch(next_task)
                    self._task_queue.task_done()
                    for mol, df in results:
                        self._result_queue.put((mol, df))
                else:
                    result_df = self.process(next_task)
                    self._task_queue.task_done()
                    self._result_queue.put((next_task, result_df))
                free_b, total_b = torch.cuda.mem_get_info(_dev)
                _gpu_dev_used_peak = max(_gpu_dev_used_peak, total_b - free_b)
            except KeyboardInterrupt:
                print(f"{self.name}: Exiting due to KeyboardInterrupt")
                return
            
    def process(self, mol_and_ebb: tuple[Molecule, Molecule]):
        mol, mol_ebb = mol_and_ebb
        sampler = Sampler(
            fpindex=self._fpindex,
            rxn_matrix=self._rxn_matrix,
            mol=mol,
            mol_ebb=mol_ebb,
            model=self._model,
            **self._sampler_opt,
        )

        tl = TimeLimit(self._time_limit)
        t_start = time.time()
        try:
            sampler.evolve(gpu_lock=self._gpu_lock, time_limit=tl,
                            num_cycles=self.num_cycles,
                            max_evolve_steps=self._max_evolve_steps)
            t_elapsed = time.time() - t_start
            df = sampler.get_dataframe()[: self._max_results]
            df['time'] = t_elapsed
            return df
            
        except KeyboardInterrupt:
            raise KeyboardInterrupt
        
        except Exception as e:
            print(f'{mol.csmiles}: {e}')
            if self._gpu_lock is not None:
                self._gpu_lock.release()

    def process_batch(self, mols: list):
        bs = BatchedSampler(
            fpindex=self._fpindex,
            rxn_matrix=self._rxn_matrix,
            mols=mols,
            model=self._model,
            max_batch_states=self.max_batch_states,
            repair_smiles=self.repair_smiles,
            abort_truncated=self.abort_truncated,
            **self._sampler_opt,
        )
        tl = TimeLimit(self._time_limit)
        t_start = time.time()
        try:
            bs.evolve(gpu_lock=self._gpu_lock, time_limit=tl,
                      num_cycles=self.num_cycles,
                      max_evolve_steps=self._max_evolve_steps)
            t_elapsed = time.time() - t_start
            per = t_elapsed / max(len(mols), 1)
            results = []
            for mol, df in zip(mols, bs.get_dataframes()):
                df = df[: self._max_results]
                df['time'] = per
                results.append((mol, df))
            return results

        except KeyboardInterrupt:
            raise KeyboardInterrupt

        except Exception as e:
            print(f'batch [{len(mols)} mols]: {e}')
            if self._gpu_lock is not None:
                try:
                    self._gpu_lock.release()
                except (ValueError, RuntimeError):
                    pass
            return [(m, None) for m in mols]


class WorkerPool:
    def __init__(
        self,
        gpu_ids: list[int | str],
        num_workers_per_gpu: int,
        task_qsize: int,
        result_qsize: int,
        **worker_opt,
    ) -> None:
        super().__init__()
        self._task_queue: TaskQueueType = mp.JoinableQueue(task_qsize)
        self._result_queue: ResultQueueType = mp.Queue(result_qsize)
        self._stats_queue = mp.Queue()
        self._gpu_ids = [str(d) for d in gpu_ids]
        self._gpu_locks = [mp.Lock() for _ in gpu_ids]
        num_gpus = len(gpu_ids)
        num_workers = num_workers_per_gpu * num_gpus
        self._workers = [
            Worker(
                task_queue=self._task_queue,
                result_queue=self._result_queue,
                stats_queue=self._stats_queue,
                gpu_id=self._gpu_ids[i % num_gpus],
                gpu_lock=self._gpu_locks[i % num_gpus],
                **worker_opt,
            )
            for i in range(num_workers)
        ]

        for w in self._workers:
            w.start()

    def submit(self, task: tuple[Molecule, Molecule], block: bool = True, timeout: float | None = None):
        self._task_queue.put(task, block=block, timeout=timeout)

    def fetch(self, block: bool = True, timeout: float | None = None):
        return self._result_queue.get(block=block, timeout=timeout)

    def kill(self):
        for w in self._workers:
            w.kill()
        self._result_queue.close()
        self._task_queue.close()

    def end(self):
        for _ in self._workers:
            self._task_queue.put(None)
        self._task_queue.join()
        # Each worker pushes a memory-stats dict on receiving its None sentinel (before task_done),
        # so once join() returns they are all queued. Drain them before terminating the workers.
        stats = []
        for _ in self._workers:
            try:
                stats.append(self._stats_queue.get(timeout=60))
            except Exception:
                break
        for w in self._workers:
            w.terminate()
        self._result_queue.close()
        self._task_queue.close()
        try:
            self._stats_queue.close()
        except Exception:
            pass
        return stats


def _count_gpus():
    return int(
        subprocess.check_output(
            "nvidia-smi --query-gpu=name --format=csv,noheader | wc -l", shell=True, text=True
        ).strip()
    )


def _print_memory_report(stats: list[dict]) -> None:
    """Print per-worker and aggregate peak memory for the sampling run (model only).

    CPU RSS is summed across workers (spawned processes are independent, so this is the run's
    host footprint, excluding other system processes). GPU torch alloc/reserved are summed
    (per-process peaks; exclude the ~few-hundred-MB CUDA context per worker). ``whole-GPU used``
    is the device-wide peak from mem_get_info (includes all workers + contexts), so it is NOT
    summed -- workers share the GPU and already observe the aggregate.
    """
    if not stats:
        return
    stats = sorted(stats, key=lambda s: (str(s["gpu_id"]), s["pid"]))
    cpu_sum = sum(s["cpu_rss_kb"] for s in stats) / 1024      # KB -> MB
    alloc_sum = sum(s["gpu_alloc"] for s in stats) / 1e6
    resv_sum = sum(s["gpu_reserved"] for s in stats) / 1e6
    dev_peak = max(s["gpu_dev_used"] for s in stats) / 1e6
    print(f"=== Memory (model only, {len(stats)} workers) ===")
    for s in stats:
        print(f"  gpu{s['gpu_id']} pid{s['pid']}: CPU RSS {s['cpu_rss_kb']/1024:7.0f} MB | "
              f"GPU alloc {s['gpu_alloc']/1e6:6.0f} MB, reserved {s['gpu_reserved']/1e6:6.0f} MB")
    print(f"  TOTAL: CPU peak RSS {cpu_sum:.0f} MB (sum) | "
          f"GPU torch alloc {alloc_sum:.0f} MB (sum), reserved {resv_sum:.0f} MB (sum) | "
          f"whole-GPU used peak {dev_peak:.0f} MB (mem_get_info, all workers+contexts)")


def run_parallel_sampling(
    input: list[Molecule],
    output: pathlib.Path,
    model_path: pathlib.Path,
    search_width: int = 24,
    exhaustiveness: int = 64,
    num_gpus: int = -1,
    num_workers_per_gpu: int = 8,
    task_qsize: int = 0,
    result_qsize: int = 0,
    time_limit: int = 1000,
    add_bb_path: str = None,
    fpindex_path: str = None,
    exact_break: bool = True,
    num_cycles: int = 1,
    input_ebb: list[Molecule] | None = None,
    mols_to_filter = None,
    filter_sim: float = 0.8,
    batch_mols: int = 1,
    max_batch_states: int = 0,
    use_kv_cache: bool = True,
    use_cuda_graph: bool = True,
    decode_dtype: str = "bf16",
    repair_smiles: bool = True,
    abort_truncated: bool = True,
    edit_distance_cpu: bool = False,
) -> None:
    num_gpus = num_gpus if num_gpus > 0 else _count_gpus()
    
    pool = WorkerPool(
        gpu_ids=list(range(num_gpus)),
        num_workers_per_gpu=num_workers_per_gpu,
        task_qsize=task_qsize,
        result_qsize=result_qsize,
        model_path=model_path,
        sampler_opt={
            "factor": search_width,
            "max_active_states": exhaustiveness,
            "mols_to_filter": mols_to_filter,
            "filter_sim": filter_sim
        },
        time_limit=time_limit,
        add_bb_path=add_bb_path,
        fpindex_path=fpindex_path,
        exact_break=exact_break,
        num_cycles=num_cycles,
        mols_to_filter=mols_to_filter,
        filter_sim=filter_sim,
        max_batch_states=max_batch_states,
        use_kv_cache=use_kv_cache,
        use_cuda_graph=use_cuda_graph,
        decode_dtype=decode_dtype,
        repair_smiles=repair_smiles,
        abort_truncated=abort_truncated,
        edit_distance_cpu=edit_distance_cpu,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    t_start_all = time.time()

    total = len(input)
    if batch_mols and batch_mols > 1:
        # Submit micro-batches; the worker runs them through BatchedSampler and emits one
        # result per molecule, so the fetch loop below still counts individual molecules.
        # BatchedSampler is not implemented for constrained pathway generation (i.e., input_ebb not None)
        for i in range(0, total, batch_mols):
            pool.submit(input[i:i + batch_mols])
    else:
        if input_ebb is None:
            input_ebb = [None] * total
        for mol, mol_ebb in zip(input, input_ebb):
            pool.submit((mol, mol_ebb))

    df_all: list[pd.DataFrame] = []
    with open(output, "w") as f:
        for _ in tqdm(range(total)):
            _, df = pool.fetch()
            if df is None or len(df) == 0:
                continue
            df.to_csv(f, float_format="%.3f", index=False, header=f.tell() == 0)
            df_all.append(df)
    
    if not df_all:
        msg = "Success rate: 0\n"
    else:
        df_merge = pd.concat(df_all, ignore_index=True)
        with open(output, "w") as f:
            df_merge.to_csv(f, float_format="%.3f", index=False)
        # canonicalize
        df_merge['target'] = df_merge['target'].apply(lambda s: Molecule(s).csmiles)
        df_merge['smiles'] = df_merge['smiles'].apply(lambda s: Molecule(s).csmiles)
        df_merge = df_merge.drop_duplicates()
        
        msg = f'{df_merge.loc[df_merge.groupby("target").idxmax()["score"]].select_dtypes(include="number").sum() / total}\n'
        count_success = len(df_merge["target"].unique())
        msg += f"Success rate: {count_success}/{total} = {count_success / total:.3f}\n"
        df_merge = df_merge[df_merge['target'] == df_merge['smiles']]
        df_merge = df_merge.drop_duplicates('target')
        count_recons = len(df_merge)
        msg += f"Reconstruction rate: {count_recons}/{total} = {count_recons / total:.3f}\n"
    elapsed_all = time.time() - t_start_all
    msg += f"Total wall time: {elapsed_all:.1f}s  throughput: {total / elapsed_all:.3f} mol/s ({total} targets)\n"
    print(msg)
    _print_memory_report(pool.end())


def run_sampling_one(
    input: Molecule,
    model_path: pathlib.Path,
    search_width: int = 24,
    exhaustiveness: int = 64,
    max_evolve_steps: int = 8,
    max_results: int = 100,
    time_limit: int = 1000,
    add_bb_path: pathlib.Path = None,
    fpindex_path: pathlib.Path = None,
    device='cuda',
    num_cycles: int = 1,
    input_ebb: Molecule | None = None,
    mols_to_filter=None,
    filter_sim=0.8,
    use_kv_cache: bool = True,
    use_cuda_graph: bool = True,
    decode_dtype: str = "bf16",
    edit_distance_cpu: bool = False,

    ) -> pd.DataFrame:

    ckpt = torch.load(model_path, map_location="cpu")
    config = OmegaConf.create(ckpt["hyper_parameters"]["config"])
    model = ReaSyn(config.model).to(device)
    if list(ckpt["state_dict"].keys())[0].startswith('model._orig_mod'):
        model.load_state_dict({k[16:]: v for k, v in ckpt["state_dict"].items()})
    else:   # for models trained w/o torchcompile
        model.load_state_dict({k[6:]: v for k, v in ckpt["state_dict"].items()})
    model.eval()
    if hasattr(model, "set_decode_options"):
        model.set_decode_options(
            use_kv_cache=use_kv_cache,
            use_cuda_graph=use_cuda_graph,
            decode_dtype=decode_dtype,
        )
    
    sampler_opt={
        "factor": search_width,
        "max_active_states": exhaustiveness,
        "mols_to_filter": mols_to_filter,
        "filter_sim": filter_sim
    }

    if fpindex_path is not None:
        _fpindex: FingerprintIndex = torch.load(fpindex_path, weights_only=False)
    else:
        _fpindex: FingerprintIndex = torch.load(config.chem.fpindex, weights_only=False)
    _rxn_matrix: ReactantReactionMatrix = torch.load(config.chem.rxn_matrix, weights_only=False)
    _fpindex.retrieval_device = torch.device(device)
    _fpindex.edit_distance_on_gpu = not edit_distance_cpu
    
    if add_bb_path:
        _fpindex_add = torch.load(add_bb_path, weights_only=False)
        num_orig_bb = len(_fpindex._molecules)
        _fpindex.extend(_fpindex_add)
        print(f'BB expanded: {num_orig_bb} -> {len(_fpindex._molecules)}')
    
    sampler = Sampler(
        fpindex=_fpindex,
        rxn_matrix=_rxn_matrix,
        mol=input,
        mol_ebb=input_ebb,
        model=model,
        **sampler_opt,
    )
    tl = TimeLimit(time_limit)
    t_start = time.time()
    sampler.evolve(gpu_lock=None, time_limit=tl,
                    num_cycles=num_cycles,
                    max_evolve_steps=max_evolve_steps)
    t_elapsed = time.time() - t_start
    df = sampler.get_dataframe()[: max_results]
    df['time'] = t_elapsed
    return df
