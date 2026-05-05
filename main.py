import matplotlib.pyplot as plt
from monai.handlers import from_engine
from torch import nn
from tqdm import tqdm
from torchsummary import summary
from monai.losses import DiceCELoss, DiceFocalLoss, TverskyLoss, GeneralizedDiceFocalLoss
from monai.inferers import sliding_window_inference
from monai.transforms import (
    AsDiscrete,
    EnsureChannelFirstd,
    Compose,
    CropForegroundd,
    LoadImaged,
    Orientationd,
    ScaleIntensityRanged,
    Spacingd,
    RandSpatialCropD,
    RemoveSmallObjects, ToTensord, RandCropByPosNegLabeld, Activations, Activationsd, AsDiscreted,
    KeepLargestConnectedComponentd, EnsureTyped, FillHolesd, RandFlipd, RandRotate90d, RandShiftIntensityd,
)

from monai.metrics import DiceMetric, HausdorffDistanceMetric, ConfusionMatrixMetric
from monai.networks.nets import UNETR, SwinUNETR, SegResNetVAE, BasicUNet, VNet

from monai.data import (
    DataLoader,
    CacheDataset,
    load_decathlon_datalist,
    decollate_batch, set_track_meta, SmartCacheDataset, ThreadDataLoader,
)

from config import configs as cf
import torch
import os

from model.FFR_unet import CSNet3D
from model.LightMUNet import LightMUNet
from model.TransBTS.TransBTS_downsample8x_skipconnection import TransBTS
from model.cotr import cotr
from model.network_backbone import UXNET

from model.unet3d import UNet3d

from segresnetv6 import SegResNet

os.environ['CUDA_VISIBLE_DEVICES'] = str(cf.cuda)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "label"], image_only=True),
            EnsureChannelFirstd(keys=["image", "label"]),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            # CropForegroundd(keys=["image", "label"], source_key="label", select_fn=lambda x: x > 0, margin=30),
            # ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=cf.crop_or_pad_size),
            ScaleIntensityRanged(keys=["image"], a_min=-200, a_max=700, b_min=0.0, b_max=1.0, clip=True),
            # Spacingd(
            #     keys=["image", "label"],
            #     pixdim=(0.35, 0.35, 0.5),
            #     mode=("bilinear", "nearest"),
            # ),
            # Spacingd(
            #     keys=["image", "label"],
            #     pixdim=(0.41, 0.41, 0.62),
            #     mode=("bilinear", "nearest"),
            # ),
            # Spacingd(
            #     keys=["image", "label"],
            #     pixdim=(0.342, 0.342, 0.45),
            #     mode=("bilinear", "nearest"),
            # ),
            # EnsureTyped(keys=["image", "label"], device=device, track_meta=False),
            # RandSpatialCropD(keys=["image", "label"], roi_size=cf.patch_size, random_size=False),

            RandCropByPosNegLabeld(
                keys=["image", "label"],
                label_key="label",
                spatial_size=cf.patch_size,
                pos=1,
                neg=1,
                num_samples=1,
                image_key="image",
                image_threshold=0,
            ),
            # RandFlipd(
            #     keys=["image", "label"],
            #     spatial_axis=[0],
            #     prob=0.10,
            # ),
            # RandFlipd(
            #     keys=["image", "label"],
            #     spatial_axis=[1],
            #     prob=0.10,
            # ),
            # RandFlipd(
            #     keys=["image", "label"],
            #     spatial_axis=[2],
            #     prob=0.10,
            # ),
            # RandRotate90d(
            #     keys=["image", "label"],
            #     prob=0.10,
            #     max_k=3,
            # ),
            # RandShiftIntensityd(
            #     keys=["image"],
            #     offsets=0.10,
            #     prob=0.50,
            # ),

        ]
    )
    val_transforms = Compose(
        [
            LoadImaged(keys=['image', 'label'], image_only=True),
            EnsureChannelFirstd(keys=['image', 'label']),
            Orientationd(keys=["image", "label"], axcodes="RAS"),
            # Spacingd(
            #     keys=["image", "label"],
            #     pixdim=(0.37, 0.37, 0.5),
            #     mode=("bilinear", "nearest"),
            # ),
            # EnsureTyped(keys=["image", "label"], device=device, track_meta=False),
            # CropForegroundd(keys=["image", "label", 'rough'], source_key="rough", select_fn=lambda x: x > 0, margin=10),
            ScaleIntensityRanged(keys=["image"], a_min=-200, a_max=700, b_min=0.0, b_max=1.0, clip=True),

        ]
    )

    data_dir = os.getcwd() + "/"
    split_json = "dataset_semi_two_inhouse.json"

    datasets = data_dir + split_json
    datalist = load_decathlon_datalist(datasets, True, "training")
    val_files = load_decathlon_datalist(datasets, True, "validation")
    train_ds = SmartCacheDataset(
        data=datalist,
        transform=train_transforms,
        cache_num=cf.train_cache_num,
        replace_rate=1.0,
        cache_rate=1.0,
        num_init_workers=cf.num_workers,
        num_replace_workers=cf.num_workers,
    )
    train_loader = ThreadDataLoader(train_ds, batch_size=cf.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_ds = CacheDataset(data=val_files, transform=val_transforms, copy_cache=False, cache_num=cf.val_cache_num,
                          cache_rate=1.0,
                          num_workers=cf.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cf.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    # model = BasicUNet(
    #     spatial_dims=3,
    #     features=(16, 32, 64, 128, 256, 32),
    #     in_channels=1,
    #     out_channels=1,
    # )
    # model = VNet(spatial_dims=3,
    #              in_channels=1,
    #              out_channels=1,
    #              act=('elu', {'inplace': True}),
    #              dropout_dim=3,
    #              bias=False)

    model = SegResNet(in_channels=1, out_channels=1, upsample_mode='deconv',
                      init_filters=8)

    # model = SwinUNETR(
    #     in_channels=cf.in_channels,
    #     out_channels=cf.out_channels,
    #     img_size=cf.patch_size,
    #     feature_size=12,
    #     attn_drop_rate=0.0,
    #     dropout_path_rate=0.0,
    # )

    # model = UXNET(
    #     in_chans=cf.in_channels,
    #     out_chans=cf.out_channels,
    #     depths=[2, 2, 2, 2],
    #     feat_size=[48, 96, 192, 384],
    #     drop_path_rate=0,
    #     layer_scale_init_value=1e-6,
    #     spatial_dims=3,
    # )
    # model = UNet3d(in_channels=1, out_channels=1)

    # model = SegResNet(in_channels=1, out_channels=1, upsample_mode='deconv')
    # model = cotr(in_channels=1, num_classes=1)

    # model = CSNet3D(channels=1,classes=1)
    # _, model = TransBTS(dataset='brats', _conv_repr=True, _pe_type="learned")

    class Dummy(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[0]

    if cf.pre_train:
        model.load_state_dict(torch.load(cf.model_dir + "/best_metric_model.pth", map_location=torch.device('cpu')))
        print("Using pretrained  UNet weights !")
        # dst = "./ssl_pretrained_weights.pth"
        # pretrained_path = os.path.normpath(dst)
        # print("Loading Weights from the Path {}".format(pretrained_path))
        # ssl_dict = torch.load(pretrained_path)
        # ssl_weights = ssl_dict["model"]
        #
        # # Generate new state dict so it can be loaded to MONAI SwinUNETR Model
        # monai_loadable_state_dict = OrderedDict()
        # model_prior_dict = model.state_dict()
        # model_update_dict = model_prior_dict
        #
        # del ssl_weights["encoder.mask_token"]
        # del ssl_weights["encoder.norm.weight"]
        # del ssl_weights["encoder.norm.bias"]
        # del ssl_weights["out.conv.conv.weight"]
        # del ssl_weights["out.conv.conv.bias"]
        #
        # for key, value in ssl_weights.items():
        #     if key[:8] == "encoder.":
        #         if key[8:19] == "patch_embed":
        #             new_key = "swinViT." + key[8:]
        #         else:
        #             new_key = "swinViT." + key[8:18] + key[20:]
        #         monai_loadable_state_dict[new_key] = value
        #     else:
        #         monai_loadable_state_dict[key] = value
        #
        # model_update_dict.update(monai_loadable_state_dict)
        # model.load_state_dict(model_update_dict, strict=True)
        # model_final_loaded_dict = model.state_dict()
        #
        # # Safeguard test to ensure that weights got loaded successfully
        # layer_counter = 0
        # for k, _v in model_final_loaded_dict.items():
        #     if k in model_prior_dict:
        #         layer_counter = layer_counter + 1
        #
        #         old_wts = model_prior_dict[k]
        #         new_wts = model_final_loaded_dict[k]
        #
        #         old_wts = old_wts.to("cpu").numpy()
        #         new_wts = new_wts.to("cpu").numpy()
        #         diff = np.mean(np.abs(old_wts, new_wts))
        #         print("Layer {}, the update difference is: {}".format(k, diff))
        #         if diff == 0.0:
        #             print("Warning: No difference found for layer {}".format(k))
        # print("Total updated layers {} / {}".format(layer_counter, len(model_prior_dict)))
        # print("Pretrained Weights Succesfully Loaded !")

    else:
        print('no per_train')
    model = model.cuda()
    input_shape = (cf.batch_size, cf.patch_size[0], cf.patch_size[1], cf.patch_size[2])
    # summary(model, input_shape)

    root_dir = cf.model_dir
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)

    # loss_function = DiceFocalLoss(sigmoid=True)
    loss_function = DiceFocalLoss(sigmoid=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cf.init_lr, weight_decay=1e-5)

    # optimizer = SGD(
    #     model.parameters(),
    #     lr=cf.init_lr * 1000,
    #     momentum=0.9,
    #     weight_decay=0.00004,
    # )
    # scaler = torch.cuda.amp.GradScaler()
    torch.backends.cudnn.benchmark = True

    def validation(epoch_iterator_val, global_step):
        model.eval()
        dummy_model = Dummy(model)
        with torch.no_grad():
            for batch in epoch_iterator_val:
                val_inputs, val_labels = (batch["image"].cuda(), batch["label"].cuda())
                batch["pred"] = sliding_window_inference(val_inputs, cf.patch_size, cf.sw_patch_size, model,
                                                         overlap=cf.patch_overlap)
                val_outputs = [post_trans(i) for i in decollate_batch(batch)]
                val_outputs = from_engine(["pred"])(val_outputs)
                dice_metric(y_pred=val_outputs, y=val_labels)
                HausdorffDistance(y_pred=val_outputs, y=val_labels)
                confusion(y_pred=val_outputs, y=val_labels)
                epoch_iterator_val.set_description("Validate (%d / %d Steps)" % (global_step, max_iterations))
            mean_dice_val = dice_metric.aggregate().item()
            mean_Hausdorff_Distance = HausdorffDistance.aggregate().item()
            mean_confusion = confusion.aggregate()[0].item()
            dice_metric.reset()
            confusion.reset()
            HausdorffDistance.reset()
        return mean_dice_val, mean_Hausdorff_Distance, mean_confusion

    def train(global_step, recall_val_best, train_loader, dice_val_best, hd_val_best, global_step_best,
              best_metric_epoch):
        model.train()
        epoch_loss = 0
        step = 0
        epoch_iterator = tqdm(train_loader, desc="Training (X / X Steps) (loss=X.X)", dynamic_ncols=True)
        for step, batch in enumerate(epoch_iterator):
            # img_name = train_ds[step][0]['image'].meta["filename_or_obj"]
            # print(img_name)
            step += 1
            x, y = (batch["image"].cuda(), batch["label"].cuda())
            # output, vae_loss = model(x)
            logit_map = model(x)
            loss = loss_function(logit_map, y)
            # segmentation_loss = loss_function(output, y)
            # vae_weight = 0.1  # VAE损失的权重
            # loss = segmentation_loss + vae_weight * vae_loss
            loss.backward()
            epoch_loss += loss.item()
            optimizer.step()

            optimizer.zero_grad()

            global_step += 1
            epoch_iterator.set_description(
                "Training (%d / %d Steps) (loss=%2.5f)" % (global_step, max_iterations, loss))
        epoch_loss /= step

        epoch_loss_values.append(epoch_loss)

        if (epoch + 1) % cf.val_interval == 0:
            train_ds.update_cache()

            # THIS SEGMENT TAKES RELATIVELY LONG (Advise Against it)

            # if (global_step % eval_num == 0 and global_step != 0) or global_step == max_iterations:
            epoch_iterator_val = tqdm(val_loader, desc="Validate (X / X Steps) (dice=X.X)", dynamic_ncols=True)
            dice_val, Hausdorff_Distance_val, confusion_val = validation(epoch_iterator_val, global_step)

            HD_values.append(Hausdorff_Distance_val)

            metric_values.append(dice_val)
            if dice_val > dice_val_best:
                recall_val_best = confusion_val
                dice_val_best = dice_val
                hd_val_best = Hausdorff_Distance_val
                global_step_best = global_step
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), os.path.join(root_dir, "best_metric_model.pth"))
                print(
                    "Model Was Saved !Current Best Avg. recall: {} Current Avg. recall: {} Current Best Avg. Dice: {} "
                    "Current Avg. Dice: {} Current Best Avg. HD: {}Current Avg. HD: {}".format(recall_val_best,
                                                                                               confusion_val,
                                                                                               dice_val_best, dice_val,
                                                                                               hd_val_best,
                                                                                               Hausdorff_Distance_val)
                )
            else:
                torch.save(model.state_dict(), os.path.join(root_dir, str(round(dice_val, 5)) + "metric_model.pth"))
                print(
                    "Model Was Not Saved !Current Best Avg. recall: {} Current Avg. recall: {} Current Best Avg. "
                    "Dice: {} Current Avg. Dice: {} Current Best Avg. HD: {}Current Avg. HD: {}".format(recall_val_best,
                                                                                                        confusion_val,
                                                                                                        dice_val_best,
                                                                                                        dice_val,
                                                                                                        hd_val_best,
                                                                                                        Hausdorff_Distance_val)
                )

        train_ds.shutdown()
        return global_step, dice_val_best, hd_val_best, global_step_best, best_metric_epoch, recall_val_best

    max_iterations = cf.total_step
    eval_num = cf.step_per_checkpoint

    post_trans = Compose([
        Activationsd(keys="pred", sigmoid=True),
        AsDiscreted(keys="pred", threshold=0.5),
        FillHolesd(keys="pred", connectivity=1),
        # KeepLargestConnectedComponentd(keys="pred", num_components=2)
    ])
    dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
    HausdorffDistance = HausdorffDistanceMetric(include_background=False, reduction='mean', percentile=95,
                                                get_not_nans=False)

    confusion = ConfusionMatrixMetric(include_background=False, metric_name='recall', get_not_nans=False)

    Optimizer_metadata = {}
    for ind, param_group in enumerate(optimizer.param_groups):
        optim_meta_keys = list(param_group.keys())
        Optimizer_metadata[f"param_group_{ind}"] = {
            key: value for (key, value) in param_group.items() if "params" not in key
        }
    global_step = 0
    dice_val_best = 0.0
    recall_val_best = 0.0
    global_step_best = 0
    hd_val_best = 0.0
    best_metric_epoch = 0
    epoch_loss_values = []
    HD_values = []
    metric_values = []

    train_ds.start()

    for epoch in range(cf.max_epochs):
        print("-" * 10)
        print(f"epoch {epoch + 1}/{cf.max_epochs}")
        # while global_step < max_iterations:
        global_step, dice_val_best, hd_val_best, global_step_best, best_metric_epoch, recall_val_best = train(
            global_step, recall_val_best, train_loader,
            dice_val_best,
            hd_val_best,
            global_step_best,
            best_metric_epoch)

    print(
        f"train completed,best_recall: {recall_val_best:.4f}  , best_metric: {dice_val_best:.4f}  ,best_HD: {hd_val_best:.4f}"
        f"at iteration: {global_step_best},best_metric_epoch: {best_metric_epoch}")

    model.load_state_dict(torch.load(os.path.join(root_dir, "best_metric_model.pth")))
    plt.figure("train", (12, 6))

    plt.subplot(1, 3, 1)
    plt.title("Unetr Iteration Average Loss")
    x = [eval_num * (i + 1) for i in range(len(epoch_loss_values))]
    y = epoch_loss_values
    plt.xlabel("Iteration")
    plt.plot(x, y)

    plt.subplot(1, 3, 2)
    plt.title("Uentr Val Mean Dice")
    x = [eval_num * (i + 1) for i in range(len(metric_values))]
    y = metric_values
    plt.xlabel("Iteration")
    plt.plot(x, y)

    plt.subplot(1, 3, 3)
    plt.title("Unetr Average Hausdorff distance Loss")
    x = [eval_num * (i + 1) for i in range(len(HD_values))]
    y = HD_values
    plt.xlabel("Iteration")
    plt.plot(x, y)
    plt.show()
    plt.savefig("result.png")


if __name__ == "__main__":
    main()
