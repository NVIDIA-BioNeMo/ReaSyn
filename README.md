<h1 align="center">Exploring Sythesizable Chemical Space with Iterative Pathway Refinements</h1>

This is the official code repository for ReaSyn V3. ReaSyn V2 was previously published in a paper titled [Exploring Sythesizable Chemical Space with Iterative Pathway Refinements](https://arxiv.org/abs/2509.16084) (ICLR 2026, Oral).

Find the Model Card++ for ReaSyn [here](model_card/overview.md).

## What is it?

ReaSyn V3 is a stereo-aware synthetic pathway generation model for small molecules. Compared to ReaSyn V2, it trains 4x faster, runs inference 6-20x faster, reduces memory by 40x, and improves reconstruction accuracy from 25% to 43%.

<p align="center">
  <img src="assets/pareto_throughput_reconstruction.png" alt="Reconstruction rate against inference time (GPU-seconds per molecule) for ReaSyn v3, ReaSyn v2, PrexSyn and SynFormer on 1,000 ChEMBL targets" width="760">
</p>

V3 reconstructs more of the ChEMBL test set than V2 while running roughly two orders of magnitude more targets per GPU-second.

## What's new in V3

- **Simpler model.** A single ~143M-parameter model replaces V2's two models (166M + 174M).
- **GPU retrieval with nvMolKit.** Building-block lookup now runs on the GPU instead of the CPU.
- **Faster decoding.** KV-cache, CUDA graphs, bf16, and batched sampling.
- **GPU edit-distance matching and repair.** Generated building blocks that do not match the catalog are repaired and matched on the GPU.
- **Stereo-aware.** Trained with stereochemistry, which improves stereo-aware reconstruction.
- **Larger building-block libraries.** 5-8M building blocks are now practical, up from 211K.

## Why it matters

- **Speed.** End-to-end inference is 6-20x faster across the GPUs tested.
- **Memory.** The building-block index shrinks about 40x, from about 130 GB to about 3.3 GB for 8.3M building blocks. The above plot uses building blocks from Enamine US Stock catalog, eMolecules, and Mcule.
- **Accuracy.** ChEMBL-1K reconstruction rises from about 25% to about 43%, driven mostly by the larger libraries.
- **Training.** 500k steps now take under a day on 8 NVIDIA H100 GPUs.

## Installation

ReaSyn V3 uses updated dependencies compared to ReaSyn V2.<br>
Run the following command to install dependencies:
```bash
conda env create -f env.yml
conda activate reasyn
```

## Data Preparation

### Reaction Teamplates
We use the 115 [reaction templates](https://github.com/wenhao-gao/synformer/tree/main/data/rxn_templates) used in [SynFormer](https://github.com/wenhao-gao/synformer). Place the data as `data/rxn_templates/comprehensive.txt`.

### Enamine Building Blocks
The building blocks used in the paper are from Enamine US Stock catalog, which are available upon request.<br>
After requesting the data from [Enamine](https://enamine.net/building-blocks/building-blocks-catalog), place the data as `data/building_blocks/building_blocks.txt`.<br>
Then, run the following command to preprocess the data:
```bash
python scripts/preprocess.py --model-config configs/train.yml
```

## Training

We provide the trained model checkpoint via [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/resources/nv-reasyn-142m-v3.ckpt) and [HuggingFace](https://huggingface.co/nvidia/NV-ReaSyn-142M-v3). Place `nv-reasyn-142m-v3.ckpt` in the `data/trained_model` directory.

ReaSyn V3 is simplified and lightweight compared to V2 the EditFlow model is removed.<br>
Run the following command to train ReaSyn for bottom-up and top-down pathway generation:
```bash
torchrun --nnodes $NUM_NODES --nproc_per_node $SUBMIT_GPUS \
         --master_addr $MASTER_ADDR --master_port $MASTER_PORT --node_rank $NODE_RANK \
         scripts/train.py -n ${exp_name} -c configs/train.yml
```
We used 8 NVIDIA H100 GPUs. Training for 500k steps took <1 day.

## Inference

### Synthesizable Molecule Reconstruction
For the Enamine and ChEMBL test sets, place `enamine_smiles_1k.txt` and `chembl_filtered_1k.txt` from [SynFormer](https://github.com/wenhao-gao/synformer/tree/main/data) in the `data` folder.

Run the following command to conduct synthesizable molecule reconstruction:
```bash
python scripts/sample.py -m ${model_path} -i ${testset_path} -o ${output_path} --num_cycles ${num_cycles} --batch_mols ${batch_size}
python scripts/eval_recon.py ${output_path}
```
We recommend using multiple GPUs for parallelized synthesizable molecule reconstruction.

### (Optional) Filtering Pathways
We additionally provide the functionality to filter out generated pathways that lead to molecules that users want to avoid (e.g., toxic molecules). We provide an example catalog of toxic molecules in `data/mols_to_filter.txt`. Set `mols_to_filter` and `filter_sim` arguments to filter synthetic pathways for molecules whose Tanimoto similarity to `mols_to_filter` is greater than `filter_sim`.<br>
For example:
```bash
python scripts/sample.py -m ${model_path} -i ${testset_path} -o ${output_path} --num_cycles ${num_cycles} --batch_mols ${batch_size} --mols_to_filter data/mols_to_filter.txt --filter_sim ${filter_sim}
```

## License
Copyright @ 2026, NVIDIA Corporation. All rights reserved.<br>
The source code is made available under Apache-2.0.<br>
The model weights are made available under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

## Contributing
This project is currently not accepting external contributions.

## Citation
If you find this repository and our paper useful, we kindly request to cite our work.
```BibTex
@article{lee2026reasyn,
  title     = {Exploring Sythesizable Chemical Space with Iterative Pathway Refinements},
  author    = {Lee, Seul and Kreis, Karsten and Veccham, Srimukh Prasad and Liu, Meng and Reidenbach, Danny and Paliwal, Saee and Nie, Weili and Vahdat, Arash},
  journal   = {International Conference on Learning Representations},
  year      = {2026}
}
```
