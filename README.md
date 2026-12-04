# CBP-HRR

按下面三步依次运行。所有脚本都用 `bash scripts/<脚本名>.sh` 启动。不想训练的话，可以直接用我们发布的权重测试，见最后一节。

## 环境

Python 3.12、PyTorch 2.9、torchvision，其余依赖见 `environment-bit.yml`。

## 第一步：预训练位平面预测器

```bash
bash scripts/pretrain_predictors.sh
```

只需跑一次，三个协议共用。

## 第二步：训练检测器

```bash
bash scripts/train_protocol1_holmes.sh    # Protocol-1（AIGI-Holmes）
bash scripts/train_protocol2_progan.sh    # Protocol-2（ForenSynths ProGAN）
bash scripts/train_protocol3_sdv14.sh     # Protocol-3（GenImage SD v1.4）
```

默认用两张卡。只有一张卡时：

```bash
GPUS=0 NPROC=1 bash scripts/train_protocol3_sdv14.sh
```

## 第三步：测试

```bash
bash scripts/test_protocol1_holmes.sh
bash scripts/test_protocol2_progan.sh
bash scripts/test_protocol3_sdv14.sh
```

## 使用我们发布的权重

权重都在 `checkpoints/` 文件夹里：

| 文件 | 内容 |
|---|---|
| `checkpoints/predictors/bitpos_06/best.pt`<br>`checkpoints/predictors/bitpos_07/best.pt`<br>`checkpoints/predictors/bitpos_08/best.pt` | 第一步的三个位平面预测器（预测第 6、7、8 位） |
| `checkpoints/protocol1_holmes/best.pt` | Protocol-1 的检测器 |
| `checkpoints/protocol2_progan/best.pt` | Protocol-2 的检测器 |
| `checkpoints/protocol3_sdv14/best.pt` | Protocol-3 的检测器 |

不训练，直接用发布的检测器测试：

```bash
CHECKPOINT=checkpoints/protocol1_holmes/best.pt bash scripts/test_protocol1_holmes.sh
CHECKPOINT=checkpoints/protocol2_progan/best.pt bash scripts/test_protocol2_progan.sh
CHECKPOINT=checkpoints/protocol3_sdv14/best.pt bash scripts/test_protocol3_sdv14.sh
```

检测器会自动加载 `checkpoints/predictors` 里的预测器，不用另外指定。检测器权重只含模型参数，可以直接测试，不能接着训练。

跳过第一步，用发布的预测器训练检测器：

```bash
PREDICTOR_DIR=checkpoints/predictors bash scripts/train_protocol3_sdv14.sh
```
