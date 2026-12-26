<!-- SECOURSES:START -->
<div align="center">

# SAM 3D Objects App: Turn One Photo Into a 3D Object

**The Meta image to 3D model with a SECourses Gradio app and 1-click installers for Windows and cloud GPUs. A 30 megapixel photo takes under a minute on an RTX 5090.**

<a href="https://www.patreon.com/posts/144931360"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="SAM 3D Objects Gradio App: 1-Click Image to 3D for Windows &amp; Cloud"></a>
<a href="https://furkangozukara.com/apps/sam-3d-objects-gradio-app-1-click-image-to-3d-for-windows-cloud/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/@SECourses"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This repository is made to be only used by SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[SAM 3D Objects Gradio App: 1-Click Image to 3D for Windows & Cloud](https://www.patreon.com/posts/144931360)**
>
> Not a member, or want to use this repository in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects)

SAM 3D Objects is a Meta foundation model that rebuilds the shape, texture and position of an object from one picture, even when a part of it is hidden.

SECourses added a Gradio app to this fork and changed the pipeline and requirements so that it installs on Windows. The installers clone this repository and bring the difficult libraries, such as PyTorch3D and gsplat, already compiled. Results are saved as PLY files.

## 📖 Guides on furkangozukara.com

- [SAM 3D Objects Gradio App: 1-Click Image to 3D for Windows & Cloud](https://furkangozukara.com/apps/sam-3d-objects-gradio-app-1-click-image-to-3d-for-windows-cloud/): Meta SAM 3D Objects Gradio app reconstructs full 3D shape, texture and layout from one image; a 30 MP image takes under 1 minute on RTX 5090.
- [Image to 3D Model with Local AI: Pixal3D vs TRELLIS.2 Tested](https://furkangozukara.com/guides/image-to-3d-model-ai-local/): Turn one photo into a 3D model on your own GPU: Pixal3D vs TRELLIS.2 in ComfyUI and our Hi3DGen app, tested with times, VRAM, print fixes and texturing.
- [Image to 3D Generation Apps](https://furkangozukara.com/topics/image-to-3d/): Generate 3D meshes from images: TRELLIS, TRELLIS 2, Hi3DGen, Hunyuan3D, TripoSR, TripoSF and SAM 3D Objects, with installers and tutorials.

## 🧩 Related SECourses apps and posts

- **[TRELLIS 2 App: Image to 3D Mesh & Texture With UniRig Auto Rigging](https://www.patreon.com/posts/147686623)**: Microsoft TRELLIS 2 premium app generates top quality 3D models with mesh and texture from images, with libraries precompiled for RTX 1000 to 5000 series GPUs. ([guide](https://furkangozukara.com/apps/trellis-2-app-image-to-3d-mesh-texture-with-unirig-auto-rigging/))
- **[TRELLIS Image to 3D: 1-Click Installers With Multi-Image Input](https://www.patreon.com/posts/117470976)**: TRELLIS V10 turns one image or 2 to 4 views of an object into a textured GLB mesh, a Gaussian splat PLY and an MP4 turntable preview, with low VRAM presets. ([guide](https://furkangozukara.com/apps/trellis-image-to-3d-1-click-installers-with-multi-image-input/))
- **[Hi3DGen Image to 3D Mesh Generator App: 1-Click Windows & Cloud](https://www.patreon.com/posts/130766890)**: Hi3DGen turns a single image into a detailed, UV-unwrapped 3D mesh on your own PC; on an RTX 5090 our dwarf example became a 344,622-face mesh in 1 minute. ([guide](https://furkangozukara.com/apps/hi3dgen-image-to-3d-mesh-generator-app-1-click-windows-cloud/))

## ❓ Questions and answers

**How do I install SAM 3D Objects on Windows?**

Use the 1-click installer from the [SAM 3D Objects post on Patreon](https://www.patreon.com/posts/144931360). It also has versions for RunPod and Massed Compute.

**Which GPUs work with the app?**

The installers support the RTX 2000 to RTX 5000 series and cloud GPUs.

**Which format does it export?**

PLY. If you need GLB, OBJ or STL with a texture, use the [TRELLIS 2 app](https://www.patreon.com/posts/147686623).

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

## Original project README

<!-- SECOURSES:END -->

# SAM 3D

SAM 3D Objects is one part of SAM 3D, a pair of models for object and human mesh reconstruction.  If you’re looking for SAM 3D Body, [click here](https://github.com/facebookresearch/sam-3d-body).

# SAM 3D Objects

**SAM 3D Team**, [Xingyu Chen](https://scholar.google.com/citations?user=gjSHr6YAAAAJ&hl=en&oi=sra)\*, [Fu-Jen Chu](https://fujenchu.github.io/)\*, [Pierre Gleize](https://scholar.google.com/citations?user=4imOcw4AAAAJ&hl=en&oi=ao)\*, [Kevin J Liang](https://kevinjliang.github.io/)\*, [Alexander Sax](https://alexsax.github.io/)\*, [Hao Tang](https://scholar.google.com/citations?user=XY6Nh9YAAAAJ&hl=en&oi=sra)\*, [Weiyao Wang](https://sites.google.com/view/weiyaowang/home)\*, [Michelle Guo](https://scholar.google.com/citations?user=lyjjpNMAAAAJ&hl=en&oi=ao), [Thibaut Hardin](https://github.com/Thibaut-H), [Xiang Li](https://ryanxli.github.io/)⚬, [Aohan Lin](https://github.com/linaohan), [Jia-Wei Liu](https://jia-wei-liu.github.io/), [Ziqi Ma](https://ziqi-ma.github.io/)⚬, [Anushka Sagar](https://www.linkedin.com/in/anushkasagar/), [Bowen Song](https://scholar.google.com/citations?user=QQKVkfcAAAAJ&hl=en&oi=sra)⚬, [Xiaodong Wang](https://scholar.google.com/citations?authuser=2&user=rMpcFYgAAAAJ), [Jianing Yang](https://jedyang.com/)⚬, [Bowen Zhang](http://home.ustc.edu.cn/~zhangbowen/)⚬, [Piotr Dollár](https://pdollar.github.io/)†, [Georgia Gkioxari](https://georgiagkioxari.com/)†, [Matt Feiszli](https://scholar.google.com/citations?user=A-wA73gAAAAJ&hl=en&oi=ao)†§, [Jitendra Malik](https://people.eecs.berkeley.edu/~malik/)†§

***Meta Superintelligence Labs***

*Core contributor (Alphabetical, Equal Contribution), ⚬Intern, †Project leads, §Equal Contribution

[[`Paper`](https://ai.meta.com/research/publications/sam-3d-3dfy-anything-in-images/)] [[`Code`](https://github.com/facebookresearch/sam-3d-objects)] [[`Website`](https://ai.meta.com/sam3d/)] [[`Demo`](https://www.aidemos.meta.com/segment-anything/editor/convert-image-to-3d)] [[`Blog`](https://ai.meta.com/blog/sam-3d/)] [[`BibTeX`](#citing-sam-3d-objects)]

**SAM 3D Objects** is a foundation model that reconstructs full 3D shape geometry, texture, and layout from a single image, excelling in real-world scenarios with occlusion and clutter by using progressive training and a data engine with human feedback. It outperforms prior 3D generation models in human preference tests on real-world objects and scenes. We released code, weights, online demo, and a new challenging benchmark.


<p align="center"><img src="doc/intro.png"/></p>

-----

<p align="center"><img src="doc/arch.png"/></p>

## Latest updates

**11/19/2025** - Checkpoints Launched, Web Demo and Paper are out.

## Installation

Follow the [setup](doc/setup.md) steps before running the following.

## Single or Multi-Object 3D Generation

SAM 3D Objects can convert masked objects in an image, into 3D models with pose, shape, texture, and layout. SAM 3D is designed to be robust in challenging natural images, handling small objects and occlusions, unusual poses, and difficult situations encountered in uncurated natural scenes like this kidsroom:

<p align="center">
  <img src="notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png" width="55%"/>
  <img src="doc/kidsroom_transparent.gif" width="40%"/>
</p>

For a quick start, run `python demo.py` or use the the following lines of code:

```python
import sys

# import inference code
sys.path.append("notebook")
from inference import Inference, load_image, load_single_mask

# load model
tag = "hf"
config_path = f"checkpoints/{tag}/pipeline.yaml"
inference = Inference(config_path, compile=False)

# load image and mask
image = load_image("notebook/images/shutterstock_stylish_kidsroom_1640806567/image.png")
mask = load_single_mask("notebook/images/shutterstock_stylish_kidsroom_1640806567", index=14)

# run model
output = inference(image, mask, seed=42)

# export gaussian splat
output["gs"].save_ply(f"splat.ply")
```

For  more details and multi-object reconstruction, please take a look at out two jupyter notebooks:
* [single object](notebook/demo_single_object.ipynb)
* [multi object](notebook/demo_multi_object.ipynb)


## SAM 3D Body

[SAM 3D Body (3DB)](https://github.com/facebookresearch/sam-3d-body) is a robust promptable foundation model for single-image 3D human mesh recovery (HMR).

As a way to combine the strengths of both **SAM 3D Objects** and **SAM 3D Body**, we provide an example notebook that demonstrates how to combine the results of both models such that they are aligned in the same frame of reference. Check it out [here](notebook/demo_3db_mesh_alignment.ipynb).

## License

The SAM 3D Objects model checkpoints and code are licensed under [SAM License](./LICENSE).

## Contributing

See [contributing](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

## Contributors

The SAM 3D Objects project was made possible with the help of many contributors.

Robbie Adkins,
Paris Baptiste,
Karen Bergan,
Kai Brown,
Michelle Chan,
Ida Cheng,
Khadijat Durojaiye,
Patrick Edwards,
Daniella Factor,
Facundo Figueroa,
Rene  de la Fuente,
Eva Galper,
Cem Gokmen,
Alex He,
Enmanuel Hernandez,
Dex Honsa,
Leonna Jones,
Arpit Kalla,
Kris Kitani,
Helen Klein,
Kei Koyama,
Robert Kuo,
Vivian Lee,
Alex Lende,
Jonny Li,
Kehan Lyu,
Faye Ma,
Mallika Malhotra,
Sasha Mitts,
William Ngan,
George Orlin,
Peter Park,
Don Pinkus,
Roman Radle,
Nikhila Ravi,
Azita Shokrpour,
Jasmine Shone,
Zayida Suber,
Phillip Thomas,
Tatum Turner,
Joseph Walker,
Meng Wang,
Claudette Ward,
Andrew Westbury,
Lea Wilken,
Nan Yang,
Yael Yungster


## Citing SAM 3D Objects

If you use SAM 3D Objects in your research, please use the following BibTeX entry.

```
@article{sam3dteam2025sam3d3dfyimages,
      title={SAM 3D: 3Dfy Anything in Images}, 
      author={SAM 3D Team and Xingyu Chen and Fu-Jen Chu and Pierre Gleize and Kevin J Liang and Alexander Sax and Hao Tang and Weiyao Wang and Michelle Guo and Thibaut Hardin and Xiang Li and Aohan Lin and Jiawei Liu and Ziqi Ma and Anushka Sagar and Bowen Song and Xiaodong Wang and Jianing Yang and Bowen Zhang and Piotr Dollár and Georgia Gkioxari and Matt Feiszli and Jitendra Malik},
      year={2025},
      eprint={2511.16624},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.16624}, 
}
```
