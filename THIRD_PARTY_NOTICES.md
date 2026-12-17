# Third-party sources and artifacts

Upstream checkouts, simulator installations, model weights and demonstration datasets are obtained separately.
Component notices are preserved in source and under [assets](assets/).
The original benchmark code is under the [Apache License 2.0](LICENSE). See [LICENSE-ASSETS.md](LICENSE-ASSETS.md) for the release assets.

| Component | Source / identity |
| --- | --- |
| SIMPLE and control/planning integrations | [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE), pinned in `versions/upstream.json` |
| Psi0 | [Psi0](https://github.com/physical-superintelligence-lab/Psi0), pinned in `versions/upstream.json` |
| Newton, Isaac Lab and simulation dependencies | `versions/newton-runtime.json` and pinned checkouts |
| AMO, Sonic, decoupled WBC and Pico | Source gitlinks and artifact hashes in `versions/` |
| Demonstrations, scenes and weights | Input manifests and asset preparation reports; downloaded separately |
| FM-DiT / DP / ACT baselines (`evaluation/baselines/`) | Ported from DextraVerse's imitation-learning core (Mars Lab, NTU; `dextraverse/algorithms/il/models`), which follows [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (MIT) for the encoder, normalizer and EMA. `act_nets.py` keeps the [ACT](https://github.com/tonyzhaozh/act) / [DETR](https://github.com/facebookresearch/detr) network code (Apache-2.0, Copyright (c) Facebook, Inc. and its affiliates) |
| GR00T N1.7 training (`training/groot/`) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T), Apache-2.0, pinned in `training/upstream.lock.json` and checked out unmodified by `training/install.py`. The weights `nvidia/GR00T-N1.7-3B` and `nvidia/Cosmos-Reason2-2B` are downloaded from Hugging Face under NVIDIA's own model licences |
| Psi-Zero training (`training/psi_zero/`) | [Psi0](https://github.com/physical-superintelligence-lab/Psi0), Apache-2.0, pinned and unmodified in the same way; weights `USC-PSI-Lab/psi-model` and `openai/clip-vit-large-patch14` under the terms of their model cards |
| FastWAM training and evaluation (`training/fastwam/`, `evaluation/policy/FastWAM/`) | [FastWAM](https://github.com/yuantianyuan01/FastWAM), MIT, pinned and unmodified in the same way; weights `Wan-AI/Wan2.2-TI2V-5B` and `Wan-AI/Wan2.1-T2V-1.3B` under the terms of their model cards |

Retain each component's license and notices when obtaining or redistributing it. Process-local adaptations are recorded in source modules and reports; pinned upstream checkouts stay unchanged.

## Third-party assets

Everything under `assets/` that is not listed here is original HumanoidWorld material under
[CC BY 4.0](LICENSE-ASSETS.md). Adapted copies (rescaled, converted to USD, with colliders and physics added)
keep the license of their source.

| Assets | Creator and source | License |
| --- | --- | --- |
| `gso_mug_green_001`, `gso_mug_white_001`, `gso_mug_yellow_001` | [Google Scanned Objects](https://fuel.gazebosim.org/1.0/GoogleResearch), Copyright 2020 Google LLC | CC BY 4.0 |
| `butter_roll_okajima_001` and its scaled copies | ["ButterRoll(Low Poly, 1.2k Tri)"](https://sketchfab.com/3d-models/butterrolllow-poly-12k-tri-37ae05c23fe34e3199ee6d2175fbe23f) by [okajima](https://sketchfab.com/okajima) | CC BY 4.0 |
| `onigiri_nestaeric_001` | ["Onigiri"](https://sketchfab.com/3d-models/onigiri-6b52802c8b174df2a09f1775a7c69f89) by [Nestaeric](https://sketchfab.com/Nestaeric) | CC BY 4.0 |
| `objects/objaverse/book_001` | ["Book01 0.1x0.2x0.3"](https://sketchfab.com/3d-models/045b91b6257141d285c74a6bf1fceb9c) by moyicat, via Objaverse | CC BY 4.0 |
| `plastic_tote_blue_lid_001`, `plastic_tote_blue_lid_half_001` | [Industrial Storage Unit ALC6441](https://github.com/danielrosehill/storage-box-3d-models/tree/main/models/ALC6441) by Daniel Rosehill | CC BY 4.0 |
| `chips_can_tape_001`, `chips_can_tape_rigid_001` (can geometry) | YCB `001_chips_can`, Calli et al. 2017 | CC BY 4.0 |
| `female_cotton_tshirt_001` | Style3D, from [newton-assets](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/style3d) | BSD-3-Clause, Newton adaptation Apache-2.0 |
| `robots/` and `bundles/inspire_rh56dfx_official/` | Unitree, INSPIRE-ROBOTS | Vendor licenses, kept beside the files |
| `materials/nvidia_vmaterials/`, MDL files of `materials/glass_water/` | NVIDIA | NVIDIA MDL Materials license, BSD-3-Clause |
| `parcel_light_grip_001`, `plastic_container_red_lid_001`, `polyhaven_cross_pein_hammer_001`, `materials/polyhaven/`, `bundles/poly_haven/`, and textures of project-built objects | [Poly Haven](https://polyhaven.com/license) | CC0 |
| `materials/ambientcg_rubber/`, marble of `office_bar_booth_b_001` | [ambientCG](https://docs.ambientcg.com/license/) | CC0 |
| `bundles/cc0_corner_sofa_001` | [3dassets.dev](https://3dassets.dev/assets/bedroom-and-living-room-furniture-corner-sofa-unit-c6974a3b) | CC0 |
| `elastic_tennis_ball_001` | [HQ PBR Tennis Ball](https://opengameart.org/content/hq-pbr-tennis-ball) by Lucian Pavel | CC0 |
| `rice_roll_drive_001`, `rice_roll_drive_rigid_001` (coat normal map only) | TextureCan Others0016 | CC0 |

The following assets are not covered by CC BY 4.0. The terms of their source apply.

| Assets | Creator and source | Terms |
| --- | --- | --- |

## Scope of the cleaned asset release

Original HumanoidWorld benchmark assets are licensed under [CC BY 4.0](LICENSE-ASSETS.md).
The release combines this Git tree with the cleaned snapshot listed in the
[asset manifest](evaluation/assets/humanoidworld.lock.json). Individual source
records identify original creators and third-party components.

| Asset records | Release notes |
| --- | --- |
| [EAI room](assets/scenes/project/eai_room_001/asset.json), [fridge variant](assets/scenes/project/eai_room_fridge_001/asset.json) | The source capture included people or screens. The release cleans selected workstations, displays, door surfaces and notices. Sampled views cannot establish that every identifying detail has been removed. |
| Lower cabinets, upper cabinets and glass doors in [the fixture registry](assets/articulated/project/) | The fixtures use the updated EAI room, door textures and cabinet-front derivatives. |
| [Bathroom door](assets/articulated/project/kosmo_home_bathroom_door_001/asset.json) and [factory room](assets/scenes/project/factory_equipment_room_001/asset.json) | The scene and fixture records identify the source scans. |
| [Laundry room](assets/scenes/project/sharpa90_laundry_075/asset.json), [washer](assets/articulated/project/sharpa90_laundry_washer_001/asset.json) and [garment](assets/objects/project/sharpa90_laundry_garment_001/asset.json) | Keep the original source and reconstruction notes with each component. |
| [Large carton](assets/objects/project/big_box_scan_20261106/asset.json), [small carton](assets/objects/project/small_box_scan_001/asset.json), [cart](assets/objects/project/trolley_scan_20261106/asset.json) and [platform trolley](assets/articulated/project/scan_platform_trolley_1106/asset.json) | Use the updated labels, body and wheel surfaces and the matching A11 input archives. |
| [Room 079](configs/examples/humanworld_kosmo_e_rooms.json) | The retained capture uses a different coordinate frame. A8, A30, A20 and B5 register the visual layers into the task frame. A20 and B5 also use rebuilt collision layers. |

## Bundled Tong indoor room

The imported room is an exception to the older external-assets overview above.
`assets/bundles/tong_indoor_room/` contains the user-supplied scene and its G1/MDL
payloads via Git LFS. Its bundle README (`assets/bundles/tong_indoor_room/README.md`, in the tag `archive/home-scenes-20261028`)
and `provenance.json` identify the files and their origin. Preserve Unitree's
BSD-3-Clause model notice, the policy-specific license, and NVIDIA/MaterialX
material notices at their original bundle locations. This import adds no
blanket license to the author's room or reference image.
