# MAP documentation

**[ICLR 2025 Oral](https://iclr.cc/virtual/2025/oral/31865)** · [Conference paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ca549a1547bc8e8ca2df968aeaf57715-Abstract-Conference.html) · [GitHub](https://github.com/wang8740/MAP) · [中文研究主页](https://wang8740.github.io/zh/#map)

## Multi-Human-Value Alignment Palette

[Xinran Wang (王欣然)](https://wang8740.github.io/) · Qi Le · Ammar Ahmed · Enmao Diao · Yi Zhou · Nathalie Baracaldo · Jie Ding · Ali Anwar

MAP helps you determine which goals a language model can meet together. You specify an expected reward target for each objective. MAP then finds reward weights for post-training or indicates that the targets may conflict.

For example, you can set a minimum level of helpfulness and ask whether a higher safety target is feasible. The targets describe averages over model outputs. They do not guarantee that every response meets a threshold.

## A two-response example

Imagine two equally likely answers. Their helpfulness and safety scores are (0.90, 0.50) and (0.50, 0.90). A model that chooses the first answer 65% of the time reaches expected scores of 0.76 and 0.64. No mixture can reach 0.80 on both objectives, because the two scores always add up to 1.40.

[Try the Python example](https://github.com/wang8740/MAP#try-map-without-a-gpu) with your own targets. It uses synthetic data and requires no GPU.

## Using MAP

- Begin with the [installation and examples](https://github.com/wang8740/MAP#installation).
- Explore the [source code](https://github.com/wang8740/MAP/tree/main/alignMAP) or browse the API reference below.
- Report implementation issues on [GitHub](https://github.com/wang8740/MAP/issues). For research questions, contact [Xinran Wang](mailto:wang8740@umn.edu).

## Citation

Please cite the [ICLR 2025 conference paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ca549a1547bc8e8ca2df968aeaf57715-Abstract-Conference.html) when using MAP. The [original preprint](https://arxiv.org/abs/2410.19198) is also available.

```bibtex
@inproceedings{ICLR2025_ca549a15,
 author = {Wang, Xinran and Le, Qi and Ahmed, Ammar and Diao, Enmao and Zhou, Yi and Baracaldo, Nathalie and Ding, Jie and Anwar, Ali},
 booktitle = {International Conference on Learning Representations},
 editor = {Y. Yue and A. Garg and N. Peng and F. Sha and R. Yu},
 pages = {81284--81313},
 title = {MAP: Multi-Human-Value Alignment Palette},
 url = {https://proceedings.iclr.cc/paper_files/paper/2025/file/ca549a1547bc8e8ca2df968aeaf57715-Paper-Conference.pdf},
 volume = {2025},
 year = {2025}
}
```

```{toctree}
:maxdepth: 2

```
