## Trained models

To compare, the top-3 recall numbers from the original paper were:
```
attr1 (texture) = 0.3746
attr2 (fabric) = 0.3930
attr3 (shape) = 0.3947
attr4 (part) = 0.4413
attr5 (style) = 0.6643
```
(It is not clear how this was exactly computed. For example, when testing on each image, were random crops performed over them and predictions averaged? This would also be a good way to see how robust the network is. Were any uncertainty estimates computed, and if so, over what?)

Their top-3 accuracy for category classification was `0.8258`.

We provide some statistics below for our pre-trained models (these can be obtained for your own model by changing the `--mode` flag when invoking `train.py`). The uncertainty estimates here arise from evaluating the valid/test set through the use of minibatches, i.e., the averages are over minibatch statistics (for an eval batch size of 128).

### epoch_520.pth

Validation statistics:
```
bbox_loss --> 0.0626 +/- 0.0121
cls_acc_top3 --> 0.9985 +/- 0.0040
cls_acc_top5 --> 0.9999 +/- 0.0010
bin_acc1_top3 --> 0.5778 +/- 0.1199
bin_acc2_top3 --> 0.5360 +/- 0.1236
bin_acc3_top3 --> 0.5586 +/- 0.1342
bin_acc4_top3 --> 0.5475 +/- 0.1387
bin_acc5_top3 --> 0.4174 +/- 0.1185
bin_acc1_top5 --> 0.6927 +/- 0.1059
bin_acc2_top5 --> 0.6735 +/- 0.1040
bin_acc3_top5 --> 0.6854 +/- 0.1070
bin_acc4_top5 --> 0.7020 +/- 0.1021
bin_acc5_top5 --> 0.5636 +/- 0.1068
```

Testing statistics:
```
bbox_loss --> 0.0574 +/- 0.0113
cls_acc_top3 --> 0.9796 +/- 0.0191
cls_acc_top5 --> 0.9955 +/- 0.0092
bin_acc1_top3 --> 0.4309 +/- 0.1180
bin_acc2_top3 --> 0.4117 +/- 0.1226
bin_acc3_top3 --> 0.4309 +/- 0.1218
bin_acc4_top3 --> 0.4059 +/- 0.1161
bin_acc5_top3 --> 0.2663 +/- 0.0981
bin_acc1_top5 --> 0.5286 +/- 0.1263
bin_acc2_top5 --> 0.5191 +/- 0.1139
bin_acc3_top5 --> 0.5389 +/- 0.1207
bin_acc4_top5 --> 0.5309 +/- 0.1064
bin_acc5_top5 --> 0.3904 +/- 0.1116
```

## Notes

Training times (per epoch) varied quite a bit depending on the load of the cluster, though at its best an epoch took ~800 seconds on a V100 GPU and 8 data loading processes in the background. For 500 epochs, this corresponds to roughly 4.62 days of training. It would definitely be a lot nicer if this could be somehow sped up.

While the code does support multi-GPU (via the `--gpu_ids` flag), I did not observe a noticeable speedup with the same batch size.