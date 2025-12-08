## Dual-Stream Temporal Order-Aware Transformer for Consumer-Centric Cloud Workload Prediction
This repository contains a PyTorch implementation of the paper “Dual-Stream Temporal Order-Aware Transformer for Consumer-Centric Cloud Workload Prediction” by Nosin Ibna Mahbub, Afsana Kabir Sinthia, Kimoon Jeong, and Eui-Nam Huh.

## Usage

### Install Dependencies
- Install Python 3.10.16 and PyTorch 2.6.0 (choose the CUDA build matching your system).
- Then install the remaining Python packages:

```bash
python -m venv .venv
source .venv/bin/activate 
pip install -r requirements.txt
# Install PyTorch 2.6.0 matching your CUDA (example: cu124)
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

### Prepare the Dataset
- Download the processed Alibaba and Bitbrain datasets from: https://drive.google.com/drive/u/1/folders/1WObz40JZVi509RvnQH_AtGbEs9137fbr and place them under `./dataset`.
- To access the Google and Azure datasets, please refer to the following repositories:
  - **Google**: [https://github.com/google/cluster-data](https://github.com/google/cluster-data)
  - **Azure**:  [https://github.com/Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)

### Train and Evaluate the Model
- Use the scripts in the `./script` folder to train and evaluate DTOFormer. For example:

```bash
bash ./script/DTOFormer.sh
```


## Contacts
If you have any questions or would like to use the code, please contact: `nimahbub@khu.ac.kr`

## Acknowledgement
We appreciate the following GitHub repositories for their valuable codebases:

- [https://github.com/thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- [https://github.com/PatchTST/PatchTST](https://github.com/PatchTST/PatchTST)
- [https://github.com/wxie9/CARD](https://github.com/wxie9/CARD)
- [https://github.com/Zero-coder/FECAM](https://github.com/Zero-coder/FECAM)


