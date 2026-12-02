# Tuning log (validation game only, 1000 steps per trial, seed 0)

| trial | model | change | val mean px | note |
|---|---|---|---|---|
| orig_base | orig_ss | (default) | 145.7 | starting point: earlier LSTM design, causal mask |
| orig_coin_sample | orig_ss | --coin sample | 144.8 | single change |
| orig_no_refiner | orig_ss | --refiner 0 | 139.1 | single change |
| orig_conf_feedback | orig_ss | --conf_fb 1 | 147.3 | single change |
| orig_floor_0.1 | orig_ss | --floor 0.1 | 144.4 | single change |
| orig_invsig_sched | orig_ss | --sched invsig | 139.3 | single change |
| orig_fb_noise_0.02 | orig_ss | --fb_noise 0.02 | 144.3 | single change |
| orig_detach_fb | orig_ss | --detach_fb 1 | 147.2 | single change |
| orig_frames_in_3 | orig_ss | --frames_in 3 | 145.6 | single change |
| orig_lr_6e-4 | orig_ss | --lr 6e-4 | 136.8 | single change |
| tracknet_lr1.5e-4 | tracknet | --lr 1.5e-4 | 159.3 | SOTA baseline LR sweep |
| tracknet_lr3e-4 | tracknet | --lr 3e-4 | 143.1 | SOTA baseline LR sweep |
| tracknet_lr6e-4 | tracknet | --lr 6e-4 | 119.7 | SOTA baseline LR sweep |
| orig_combo1 | orig_ss | --lr 6e-4 --refiner 0 | 138.0 | greedy add no_refiner |
| orig_combo2 | orig_ss | --lr 6e-4 --sched invsig | 139.1 | greedy add invsig_sched |
**Selected for final runs:** ours = orig_ss --lr 6e-4 (val 136.8 px); tracknet lr = 6e-4 (val 119.7 px). Test games untouched until now.
| hint_lr3e-4 | hint | --lr 3e-4 | 197.1 | hint channel LR trial |
| hint_lr6e-4 | hint | --lr 6e-4 | 111.9 | hint channel LR trial |
**Selected hint lr = 6e-4**
| tnv2_lr3e-4 | tracknetv2 | --lr 3e-4 --batch 16 | 626.5 | TrackNetV2 LR trial |
| tnv2_lr1e-3 | tracknetv2 | --lr 1e-3 --batch 16 | 302.9 | TrackNetV2 LR trial |
| tnv2_lr3e-3 | tracknetv2 | --lr 3e-3 --batch 16 | 346.3 | TrackNetV2 LR trial |
**Selected tracknetv2 lr = 1e-3 (batch 16)**
| tnv2_lr1e-3_12k | tracknetv2 | --lr 1e-3 --batch 16 --steps 12000 | 96.5 | budget check (3k collapsed, val 227.0) |
**Selected tracknetv2 steps = 12000**
