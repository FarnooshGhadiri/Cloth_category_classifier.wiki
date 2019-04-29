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

We provide some statistics below for our pre-trained models (these can be obtained for your own model by changing the `--mode` flag when invoking `train.py`).

### epoch_520.pth

Validation statistics:
```
bbox_loss --> 0.0629 +/- 0.0157
cls_acc_top3 --> 0.9983 +/- 0.0070
cls_acc_top5 --> 0.9999 +/- 0.0015
bin_acc1_top3 --> 0.5573 +/- 0.2315
bin_acc2_top3 --> 0.5383 +/- 0.1696
bin_acc3_top3 --> 0.5490 +/- 0.1979
bin_acc4_top3 --> 0.5450 +/- 0.1845
bin_acc5_top3 --> 0.4117 +/- 0.1824
bin_acc1_top5 --> 0.6557 +/- 0.2205
bin_acc2_top5 --> 0.6689 +/- 0.1570
bin_acc3_top5 --> 0.6804 +/- 0.1823
bin_acc4_top5 --> 0.7032 +/- 0.1510
bin_acc5_top5 --> 0.5583 +/- 0.1821
```

Testing statistics:
```
bbox_loss --> 0.0574 +/- 0.0144
cls_acc_top3 --> 0.9796 +/- 0.0297
cls_acc_top5 --> 0.9955 +/- 0.0136
bin_acc1_top3 --> 0.4221 +/- 0.2133
bin_acc2_top3 --> 0.4046 +/- 0.1693
bin_acc3_top3 --> 0.4260 +/- 0.1827
bin_acc4_top3 --> 0.4034 +/- 0.1607
bin_acc5_top3 --> 0.2601 +/- 0.1568
bin_acc1_top5 --> 0.5188 +/- 0.2258
bin_acc2_top5 --> 0.5132 +/- 0.1645
bin_acc3_top5 --> 0.5333 +/- 0.1853
bin_acc4_top5 --> 0.5307 +/- 0.1539
bin_acc5_top5 --> 0.3841 +/- 0.1811
```

## Notes

Training times (per epoch) varied quite a bit depending on the load of the cluster, though at its best an epoch took ~800 seconds on a V100 GPU and 8 data loading processes in the background. For 500 epochs, this corresponds to roughly 4.62 days of training. It would definitely be a lot nicer if this could be somehow sped up.

While the code does support multi-GPU (via the `--gpu_ids` flag), I did not observe a noticeable speedup with the same batch size.