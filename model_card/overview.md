# Model Overview

### Model NSpect ID
NSPECT-NZMC-4JKB

### Description:

ReaSyn is a model for predicting the synthesis pathway, reaction steps from reactants to final product(s), for a target product molecule. When the target molecule cannot be synthesized directly using known reaction steps, ReaSyn will generate the pathways for the most structurally similar, synthesizable analog of the target molecule. The model uses an encoder-decoder Transformer architecture, where a full synthetic pathway is represented as a text sequence, and generates pathways using both bottom-up and top-down tree traversal. ReaSyn v3 is a simplified and lightweight version of ReaSyn v2: it removes the Edit Flow model, leaving a single autoregressive model, and adds acceleration for training and inference as well as memory savings.

This model is ready for commercial or non-commercial use. <br>

### License/Terms of Use:

GOVERNING TERMS: Use of this model is governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). ReaSyn source code is licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). <br>

### Deployment Geography:
Global <br>

### Use Case: <br>
ReaSyn v3 is a model for predicting the synthetic pathway, reaction steps from reactants to final product(s), for a target product molecule. The model can be used in the pharmaceutical and chemical industries and in academic research to identify how to synthesize a molecule, help chemists in planning a first time synthesis of a molecule, the optimization of an existing synthesis pathway, or the filtering of candidate molecules based on ease of synthesis. <br>

### Release Date:  <br>
Github 12/16/2026 via https://github.com/NVIDIA-BioNeMo/ReaSyn <br>
NGC (NVIDIA GPU Cloud) 12/16/2026 via https://catalog.ngc.nvidia.com/orgs/nvidia/clara/resources/nv-reasyn-142m-v3.ckpt <br>
Hugging Face 12/16/2026 via https://huggingface.co/nvidia/NV-ReaSyn-142M-v3 <br>

## References(s):
Research paper: "Exploring Synthesizable Chemical Space with Iterative Pathway Refinements" https://arxiv.org/abs/2509.16084 <br>

## Model Architecture:
**Architecture Type:** Transformer <br>
**Network Architecture:** Other: Encoder-decoder Transformer <br>

ReaSyn v3 utilizes an encoder-decoder Transformer architecture which takes a molecular SMILES (Simplified Molecular Input Line Entry System) string as input and outputs its synthetic pathway autoregressively. Encoder contains 6 layers and decoder contains 10 layers. Both encoder and decoder have a hidden size of 768, 16 attention heads, and a feed-forward dimension of 4096. Unlike ReaSyn v2, ReaSyn v3 does not include the Edit Flow model. <br>

**Number of model parameters:** 1.4 x 10^8 (approximately 142.9M) <br>

## Input(s): <br>
**Input Type(s):** Text <br>
**Input Format(s):** SMILES string <br>
**Input Parameters:** One-Dimensional (1D) <br>
**Other Properties Related to Input:** Maximum input length is 192 tokens. <br>

## Output(s): <br>
**Output Type(s):** Text <br>
**Output Format(s):** Molecular synthetic pathway <br>
**Output Parameters:** One-Dimensional (1D) <br>
**Other Properties Related to Output:** Maximum output length is 256 tokens. <br>

Our AI models are designed and/or optimized to run on NVIDIA GPU-accelerated systems. By leveraging NVIDIA’s hardware (e.g. GPU cores) and software frameworks (e.g., CUDA libraries), the model achieves faster training and inference times compared to CPU-only solutions. <br>

## Software Integration:
**Runtime Engine(s):** Torch <br>
**Supported Hardware Microarchitecture Compatibility:** <br>
* NVIDIA Ampere <br>
* NVIDIA Blackwell <br>
* NVIDIA Hopper <br>

**Preferred Operating System(s):** Linux <br>

The integration of foundation and fine-tuned models into AI systems requires additional testing using use-case-specific data to ensure safe and effective deployment. Following the V-model methodology, iterative testing and validation at both unit and system levels are essential to mitigate risks, meet technical and functional requirements, and ensure compliance with safety and ethical standards before deployment. <br>

## Model Version(s):
ReaSyn v3 (NV-ReaSyn-142M-v3) <br>

ReaSyn v3 can be integrated into an AI system through its Python package and command-line scripts: the system passes target molecules as SMILES strings and receives predicted synthesis pathways, for example to rank or filter candidate molecules by synthesizability inside a molecule-design or virtual-screening pipeline. <br>

## Training, Testing, and Evaluation Datasets:

### Training Dataset:

**SynFormer Reaction Templates** <br>
**Link:** https://github.com/wenhao-gao/synformer/blob/main/data/rxn_templates/comprehensive.txt <br>
**Data Modality:** Text <br>
**Text Training Data Size:** 1 Billion to 10 Trillion Tokens <br>
**Data Collection Method by dataset:** Manually-Collected <br>
**Labeling Method by dataset:** Automated <br>
**Properties:** 115 molecular reaction templates. Modality: text. Nature of the content: publicly available chemical reaction rules curated by chemists; no personal data or copyright-protected content. Linguistic characteristics: not natural language; each template is a machine-readable SMARTS (SMILES Arbitrary Target Specification) string. <br>

**Building Blocks in Enamine US Stock retrieved in October 2023** <br>
**Link:** https://enamine.net/building-blocks/building-blocks-catalog <br>
**Data Modality:** Text <br>
**Text Training Data Size:** 1 Billion to 10 Trillion Tokens <br>
**Data Collection Method by dataset:** Manually-Collected <br>
**Labeling Method by dataset:** Not Applicable <br>
**Properties:** 211,220 building block molecules. Modality: text. Nature of the content: commercially available chemical compounds from the Enamine US stock catalog; no personal data. Linguistic characteristics: not natural language; each molecule is a machine-readable SMILES string. <br>

### Testing Dataset:

**ChEMBL Test Set** <br>
**Link:** https://github.com/wenhao-gao/synformer/blob/main/data/chembl_filtered_1k.txt <br>
https://www.ebi.ac.uk/chembl <br>
**Data Collection Method by dataset:** Manually-Collected <br>
**Labeling Method by dataset:** Not Applicable <br>
**Properties:** 1,000 molecules randomly selected from ChEMBL to evaluate synthesizable molecule reconstruction. Modality: text. Nature of the content: publicly available bioactive drug-like molecules curated from the literature; no personal data. Linguistic characteristics: not natural language; each molecule is a machine-readable SMILES string. <br>

### Evaluation Dataset:

**Enamine REAL Test Set** <br>
**Link:** https://github.com/wenhao-gao/synformer/blob/main/data/enamine_smiles_1k.txt <br>
https://enamine.net/compound-collections/real-compounds/real-database <br>
**Data Collection Method by dataset:** Manually-Collected <br>
**Labeling Method by dataset:** Not Applicable <br>
**Properties:** 1,000 molecules randomly selected from Enamine REAL to evaluate synthesizable molecule reconstruction. Modality: text. Nature of the content: publicly available make-on-demand chemical compounds; no personal data. Linguistic characteristics: not natural language; each molecule is a machine-readable SMILES string. <br>

## Inference:
**Acceleration Engine:** PyTorch, with key-value (KV) cache decoding in Brain Floating Point 16 (BF16) precision <br>
**Test Hardware:** <br>
* NVIDIA Ampere A100 <br>
* NVIDIA Hopper H100 <br>
* NVIDIA Blackwell B200 <br>

## Ethical Considerations:

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal model team to ensure this model meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

For more detailed information on ethical considerations for this model, please see the [Model Card++ Bias, Explainability, Safety & Security, and Privacy Subcards](https://github.com/NVIDIA-BioNeMo/ReaSyn/tree/main/model_card). <br>

Users are responsible for ensuring the physical properties of model-generated molecules are appropriately evaluated and comply with applicable safety regulations and ethical standards. <br>

Please report model quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/). <br>
