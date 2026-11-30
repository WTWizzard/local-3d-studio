# Third-party notices

## Tencent Hunyuan 3D 2.0

Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate.

The **MIT license** applies to the independently authored application. The Tencent inference code, model weights, examples and generated outputs from that model are absent from this distribution. The installer obtains the inference source from GitHub and the selected checkpoint from Hugging Face after the user reviews and accepts the applicable terms and confirms authorization. It keeps each upstream LICENSE and NOTICE with its corresponding local download.

- Sections 1(l), 2 and 5(c) limit the grant to the defined Territory. The **European Union, United Kingdom and South Korea** are excluded. Section 5(c) extends territorial restrictions to outputs and results. Separate permission from Tencent is needed for uses outside the grant.
- Sections 3(a)–(d) specify conditions for any permitted redistribution, including passing along the agreement, marking modified files, and including a notice. Section 3(e) requires a prominent disclosure of the actual provider's full legal name and entity and of Tencent's non-affiliation when a provider uses or deploys the Tencent Works to supply a product, service or functionality to third parties. This repo delivers standalone original source for use on the operator's own PC. Tencent is unaffiliated with this project and does not sponsor or endorse it.
- The agreement includes an Acceptable Use Policy, separate commercial terms above its stated user threshold, and a restriction on using the Works or outputs to improve other AI models. Review both complete documents and the notices before using or redistributing any Tencent materials.

[Pinned Tencent source license](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/f8db63096c8282cb27354314d896feba5ba6ff8a/LICENSE) · [Source notice](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/f8db63096c8282cb27354314d896feba5ba6ff8a/NOTICE) · [Pinned Tencent model license](https://huggingface.co/tencent/Hunyuan3D-2mv/blob/3a761b539b29fe4ff64714813aa9560fd66f5de0/LICENSE) · [Model notice](https://huggingface.co/tencent/Hunyuan3D-2mv/blob/3a761b539b29fe4ff64714813aa9560fd66f5de0/NOTICE)

## Other dependencies

PyTorch and torchvision are installed from the official PyTorch wheel index. Gradio, Trimesh, Pillow, NumPy, scikit-image, PyMeshLab, fast-simplification, rembg, ONNX Runtime and their dependencies are fetched separately and retain their own licenses and notices. The installer retrieves the U²-NetP ONNX file from rembg's official model release. Consult the [rembg license](https://github.com/danielgatis/rembg/blob/main/LICENSE.txt) and [U²-Net upstream license](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) for the corresponding attribution and terms.

## Optional Pixal3D runtime

Pixal3D code and model weights are distributed by Tencent ARC under MIT. The optional installer fetches the geometry checkpoints from the official repository and preserves its license and notice. It separately obtains Meta DINOv3 under Meta's DINOv3 License Agreement and requires authorized Hugging Face access to the official checkpoint. NAF, NATTEN, CuMesh, FlexGEMM, O-Voxel and Triton Windows retain their own licenses and notices. The native Windows installer verifies SHA-256 pins for the LocalMesh Engine CUDA wheels and for dreamrec's Ada NATTEN wheel. Both launchers use O-Voxel with its eager import of the texture exporter removed locally. The project's public source archive contains none of these third-party assets.

[Pixal3D source license](https://github.com/TencentARC/Pixal3D/blob/f7cf38429b0bd264f1995f0f8743a88b1c728b94/LICENSE) · [Pixal3D model notice](https://huggingface.co/TencentARC/Pixal3D/blob/b0cb2e1b794cab9aa0ac38a95d794a4d9337437f/NOTICE) · [Meta DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) · [NAF license](https://github.com/valeoai/NAF/blob/37f2dfc180f2de53d98bd601109c0da0dd6b0f43/LICENSE) · [TRELLIS.2 / O-Voxel license](https://github.com/microsoft/TRELLIS.2/blob/75fbf0183001ed9876c8dbb35de6b68552ee08bd/LICENSE)

[LocalMesh Engine Windows CUDA wheel release](https://github.com/Quentincls/localmesh-engine/releases/tag/wheels-cp312-cu128) · [Ada NATTEN wheel notice](https://github.com/dreamrec/ComfyUI-Pixal3D/blob/be0ab403558523575c6beadd1f3e62c68f17ca7a/NOTICE.md) · [Triton Windows](https://pypi.org/project/triton-windows/3.4.0.post21/)
