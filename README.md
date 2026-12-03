# CBP-HRR

按下面三步依次运行。所有脚本都用 `bash scripts/<脚本名>.sh` 启动。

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

训练时间长，建议放到后台：

```bash
mkdir -p logs
setsid nohup bash scripts/train_protocol3_sdv14.sh > logs/train_protocol3.log 2>&1 < /dev/null &
```

## 第三步：测试

```bash
bash scripts/test_protocol1_holmes.sh
bash scripts/test_protocol2_progan.sh
bash scripts/test_protocol3_sdv14.sh
```
