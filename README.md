<h1 align="center">(IEEE TCE'26) Dual-Stream Temporal Order-Aware Transformer for Consumer-Centric Cloud Workload Prediction</h1>

<p align="center">
This repository contains the code for our <b>IEEE Transactions on Consumer Electronics (2026)</b> paper
<i>“Dual-Stream Temporal Order-Aware Transformer for Consumer-Centric Cloud Workload Prediction,”</i>
where we propose <b>DTOFormer</b>, a dual-stream temporal order-aware Transformer for deployable workload prediction in consumer cloud platforms.
</p>

<p align="center">
If you find our work useful in your research, please consider giving a star ⭐ and citation 📚:
</p>

```bibtex
@article{mahbub2026dual,
  title={Dual-Stream Temporal Order-Aware Transformer for Consumer-Centric Cloud Workload Prediction},
  author={Mahbub, Nosin Ibna and Sinthia, Afsana Kabir and Jeong, Kimoon and Huh, Eui-Nam},
  journal={IEEE Transactions on Consumer Electronics},
  year={2026},
  publisher={IEEE}
}
```

**Abstract**

---

Modern consumer electronics services rely on cloud back-ends whose responsiveness shapes the Quality of Experience (QoE) that end users perceive. Sustaining QoE while limiting energy and cost requires proactive autoscaling, which depends on accurate forecasting of the periodic, bursty, and non-stationary workloads that consumer demand generates. Recent transformer-based forecasting methods outperform traditional workload prediction approaches, but they remain limited for consumer-serving workloads with temporal-order dependence, distribution shifts, periodic demand variation, and sudden bursts. Therefore, this paper proposes DTOFormer, a Dual-Stream Temporal Order-aware Transformer for deployable workload prediction in consumer cloud platforms. DTOFormer combines linear trend modeling with Fourier-based De-stationary Attention to preserve sequential continuity and capture non-stationary seasonal patterns. In addition, we introduce a Recomposition-aware Decayed Loss (RaDeL) to mitigate gradient imbalance through coupled supervision of the individual streams and the recomposed prediction. Extensive experiments demonstrate that DTOFormer achieves average reductions of 16.4% in MAE and 19.9% in MSE over state-of-the-art (SOTA) forecasting models. Furthermore, when deployed in a proactive autoscaling configuration on Kubernetes, DTOFormer lowers the request timeout rate from 0.34% to 0.11% and reduces the average pod count from 25.7 to 20.9 relative to reactive autoscaling. These results establish DTOFormer as a practical and reliable solution for QoE-preserving workload prediction in consumer-centric cloud ecosystems.

<p align="center">
  <img src="figures/dtoformer_framework.png" width="100%" alt="Overview of the DTOFormer framework (trend stream, seasonal stream with Fourier-based de-stationary attention, and recomposition)."/>
</p>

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