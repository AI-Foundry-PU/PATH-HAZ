# When, Where, What: Structural Guarantees for Travel Time Prediction on Temporal Graphs

This repository contains the official code of the paper
**When, Where, What: Structural Guarantees for Travel Time Prediction on Temporal Graphs (NeurIPS 2026)**.

<p align="center">
<img src=./model_architecture.png width=800>
</p>


### Dependencies
- Python 3.11
- PyTorch 2.10.0 (build matching your CUDA version)
- `torch-geometric` 2.6.1

Install the additional dependencies as follows:

```shell
$ pip install -r requirements.txt
```

Optional: PCGrad (`--multi_task_method pcgrad`) uses [Nash-MTL](https://github.com/AvivNavon/nash-mtl), installed with

```shell
$ git clone https://github.com/AvivNavon/nash-mtl pathhaz/third_party/nash_mtl
$ pip install cvxpy
```

### Data
The datasets will be shared soon.

### Train
`scripts/configs/` holds the configuration of each benchmark selected by validation RMSE (search space in the paper's appendix). Run

```shell
$ CONFIG=scripts/configs/logistics.env SEED=42 bash scripts/train.sh
$ CONFIG=scripts/configs/hsr.env SEED=42 bash scripts/train.sh
$ CONFIG=scripts/configs/avl.env SEED=42 bash scripts/train.sh
```

Checkpoints and results are written to `runs/<benchmark>/`.

### Evaluate
Run

```shell
$ bash scripts/eval.sh logistics runs/logistics/logistics_seed42_????????_??????.pt
$ bash scripts/eval.sh hsr runs/hsr/hsr_seed42_????????_??????.pt
$ bash scripts/eval.sh avl runs/avl/avl_seed42_????????_??????.pt
```

This writes the metrics to `runs/<benchmark>/eval.json`.

### Credits

If you use this code, please cite

```
@inproceedings{buginga2026when,
  title={When, Where, What: Structural Guarantees for Travel Time Prediction on Temporal Graphs},
  author={Buginga, Gabriel and Dias Vilela, Gabriel and Zhou, Jincheng and Tawarmalani, Mohit and Ribeiro, Bruno},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

### License
See `LICENSE`.
