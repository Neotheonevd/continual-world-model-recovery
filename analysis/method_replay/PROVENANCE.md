# Figure assets

`record.json` and the MuJoCo images are a replay of a selected S06 Reacher episode. The retained model chose the correct previously learned dynamics and reached the goal. The original model shared the first five physical actions and failed by the same 50-step deadline. The episode was selected to illustrate this contrast. Aggregate figures use all recorded cases. The rollout can be reproduced with `analysis/capture_visual_method.py` using the S06 data and simulator.

`b601_pusht_6s.png` is a camera frame taken six seconds into the public LeWAM B601 video `videos/observation.images.zed_left/chunk-000/file-000.mp4`, SHA-256 `ec77889c038deb9b8d41df368751596b6a0eb22878193b5f26e38271966c4aef`. It is used as task context. The photograph and its crop are by the LeWAM dataset authors and licensed under Apache 2.0. [Source dataset](https://huggingface.co/datasets/ehalicki/lewam_eval_pusht_diffusion_wide) · [License](APACHE-2.0.txt)

The compact layout was informed by the separation of environment and method in [World-in-World](https://world-in-world.github.io/) and by the observation-to-execution flow in [SILVR](https://openreview.net/pdf/4d2645238eebe80e86f093bf55685a8b61a944ef.pdf), both ICLR 2026.
