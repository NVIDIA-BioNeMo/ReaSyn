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
from omegaconf import DictConfig, OmegaConf

from reasyn.chem.fpindex import create_fingerprint_index_cache
from reasyn.chem.matrix import create_reactant_reaction_matrix_cache
from reasyn.chem.mol import FingerprintOption


@click.command()
@click.option("--model-config", type=OmegaConf.load, required=True)
def preprocess(model_config: DictConfig):
    building_block_path = pathlib.Path(model_config.chem.building_block_path)
    reaction_path = pathlib.Path(model_config.chem.reaction_path)
    if 'rxn_matrix' in model_config.chem:
        out_rxn = pathlib.Path(model_config.chem.rxn_matrix)
    
    out_fp = pathlib.Path(model_config.chem.fpindex)
    fp_option = FingerprintOption(**model_config.chem.fp_option)
    if not out_fp.exists() or click.confirm(f"{out_fp} already exists. Overwrite?"):
        out_fp.parent.mkdir(parents=True, exist_ok=True)

        # For the nvmolkit engine, source the packed (num_bb, n_bits // 32) fingerprints from a
        # precomputed .npy when chem.fpindex_npy is given; otherwise compute them on the GPU.
        packed_fp_path = None
        if fp_option.engine == "nvmolkit" and "fpindex_npy" in model_config.chem:
            _npy = pathlib.Path(model_config.chem.fpindex_npy)
            if _npy.exists():
                packed_fp_path = _npy
            else:
                print(f"[preprocess] fpindex_npy {_npy} not found; computing packed fingerprints on GPU.")

        fpindex = create_fingerprint_index_cache(
            molecule_path=building_block_path,
            cache_path=out_fp,
            fp_option=fp_option,
            packed_fp_path=packed_fp_path,
        )
        print(f"Number of molecules: {len(fpindex.molecules)}")
        if fp_option.engine == "nvmolkit":
            src = f"from {packed_fp_path}" if packed_fp_path is not None else "computed on GPU"
            print(f"Saved packed-only nvmolkit index {tuple(fpindex._packed_fp.shape)} ({src}) to {out_fp}")
        else:
            print(f"Saved index to {out_fp}")

    if 'rxn_matrix' in model_config.chem:
        if not out_rxn.exists() or click.confirm(f"{out_rxn} already exists. Overwrite?"):
            out_rxn.parent.mkdir(parents=True, exist_ok=True)

            m = create_reactant_reaction_matrix_cache(
                reactant_path=building_block_path,
                reaction_path=reaction_path,
                cache_path=out_rxn,
            )
            print(f"Number of reactants: {len(m.reactants)}")
            print(f"Number of reactions: {len(m.reactions)}")
            print(f"Saved matrix to {out_rxn}")


if __name__ == "__main__":
    preprocess()
