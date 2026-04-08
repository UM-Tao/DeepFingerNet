import numpy as np
import scipy.io, scipy.interpolate
import pathlib
import matplotlib.pyplot as plt
import torch
import pytorch_lightning as pl
from pytorch_model_summary import summary
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import scipy.ndimage
import plotly.tools as tls
from pytorch_lightning.callbacks import Callback
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

L_FREQ, H_FREQ = 40, 300  # Lower and upper filtration bounds
CHANNELS_NUM = 62  # Number of channels in ECoG data
WAVELET_NUM = 40  # Number of wavelets in the indicated frequency range, with which the convolution is performed
DOWNSAMPLE_FS = 100  # Desired sampling rate
time_delay_secs = 0.2  # Time delay hyperparameter

current_fs = DOWNSAMPLE_FS

TYPE = "train"  # Script modes: "train" and "test"
#model_to_test = f"E:\project report/1.ckpt"
#model_to_test = f'E:\project report\救命的东西/upp-s1-256-epoch=13-corr_mean_val=0.704688549041748.ckpt'


class DeepFingerNetDataset(Dataset):

    def __init__(self, path_to_ecog_data: str,
                 path_to_fingerflex_data: str, sample_len: int, train=False):

        self.ecog_data, self.fingerflex_data = np.load(path_to_ecog_data).astype('float32'), \
            np.load(path_to_fingerflex_data).astype('float32')

        self.duration = self.ecog_data.shape[2]
        self.sample_len = sample_len  # sample size
        self.stride = 1  # stride between samples
        self.ds_len = (self.duration - self.sample_len) // self.stride
        self.train = train

        print("Duration: ", self.duration, "Ds_len:", self.ds_len)

    def __len__(self):
        return self.ds_len

    def __getitem__(self, index):
        sample_start = index * self.stride
        sample_end = sample_start + self.sample_len

        ecog_sample = self.ecog_data[..., sample_start:sample_end]  # x

        fingerflex_sample = self.fingerflex_data[..., sample_start:sample_end]  # y

        return ecog_sample, fingerflex_sample


class DeepFingerNetDatamodule(pl.LightningDataModule):

    def __init__(self, sample_len: int, data_dir=f'E:/Phd Projects/DeepFingerNet/BCIIV_Dataset/data/',
                 batch_size=128, add_name=""):
        super().__init__()
        self.data_dir = data_dir  # Path to data folder
        self.sample_len = sample_len  # Sample size
        self.batch_size = batch_size  # Dataloader batch size
        self.add_name = add_name  # dataset name

    def setup(self, stage=None):
        if stage is None or stage == "fit":
            self.train = DeepFingerNetDataset(f"{self.data_dir}/train/ecog_data{self.add_name}.npy",
                                               f"{self.data_dir}/train/fingerflex_data{self.add_name}.npy",
                                               self.sample_len, train=True)

            self.val = DeepFingerNetDataset(f"{self.data_dir}/val/ecog_data{self.add_name}.npy",
                                             f"{self.data_dir}/val/fingerflex_data{self.add_name}.npy",
                                             self.sample_len)



    def train_dataloader(self):
        return DataLoader(self.train, batch_size=self.batch_size, num_workers=4, shuffle=True,persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val, batch_size=self.batch_size)




def correlation_metric(x, y):

    cos_metric = nn.CosineSimilarity(dim=-1, eps=1e-08)

    cos_sim = torch.mean(cos_metric(x, y))

    return cos_sim


def corr_metric(x, y):

    assert x.shape == y.shape
    r = np.corrcoef(x, y)[0, 1]
    return r


class BaseEcogFingerflexModel(pl.LightningModule):

    def __init__(self, model):
        super().__init__()
        self.model = model  # Pytorch model
        self.lr = 8.42e-5

    def training_step(self, batch, batch_idx):
        x, y = batch

        y_hat = self.model(x)

        loss = F.mse_loss(y_hat, y)
        corr = correlation_metric(y_hat, y)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"cosine_dst_train", corr, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return 0.5 * loss + 0.5 * (1. - corr)  # возврат значения функции потерь
        #return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model(x)
        loss = F.mse_loss(y_hat, y)

        corr = correlation_metric(y_hat, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("cosine_dst_val", corr, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return y_hat  # Return the result for the validation callback

    def test_step(self, batch, batch_idx):
        x, y = batch

        y_hat = self.model(x)

        loss = F.mse_loss(y_hat, y)
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr,
                                     weight_decay=1e-6)  # set optimizer, lr and L2 regularization coeff
        return optimizer

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, dilation=1, p_conv_drop=0.1):
        super(ConvBlock, self).__init__()

        # use it instead stride.

        self.conv1d = nn.Conv1d(in_channels, out_channels,
                                kernel_size=kernel_size,
                                bias=False,
                                padding='same')

        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.GELU()
        self.drop = nn.Dropout(p=p_conv_drop)

        self.downsample = nn.MaxPool1d(kernel_size=stride, stride=stride)

        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x = self.conv1d(x)

        # norm by last axis.
        x = torch.transpose(x, -2, -1)
        x = self.norm(x)
        x = torch.transpose(x, -2, -1)

        x = self.activation(x)

        x = self.drop(x)

        x = self.downsample(x)

        return x



class ConvBlock_up(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, dilation=1, p_conv_drop=0.1):
        super(ConvBlock_up, self).__init__()

        # use it instead stride.

        self.conv1d = nn.Conv1d(in_channels, out_channels,
                                kernel_size=kernel_size,
                                bias=False,
                                padding='same')

        self.conv1d_2 = nn.Conv1d(out_channels, out_channels,
                                kernel_size=kernel_size,
                                bias=False,
                                padding='same')

        self.norm = nn.LayerNorm(in_channels)
        self.norm_2 = nn.LayerNorm(out_channels)
        self.activation = nn.GELU()
        self.drop = nn.Dropout(p=p_conv_drop)

        self.downsample = nn.MaxPool1d(kernel_size=stride, stride=stride)

        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):

        # norm by last axis.
        x = torch.transpose(x, -2, -1)
        x = self.norm(x)
        x = torch.transpose(x, -2, -1)

        x = self.activation(x)

        x = self.conv1d(x)

        x = self.drop(x)

        x = torch.transpose(x, -2, -1)
        x = self.norm_2(x)
        x = torch.transpose(x, -2, -1)
        x = self.activation(x)

        x = self.conv1d_2(x)

        return x



class UpConvBlock(nn.Module):

    def __init__(self, scale, **args):
        super(UpConvBlock, self).__init__()
        self.conv_block_up = ConvBlock_up(**args)
        self.upsample = nn.Upsample(scale_factor=scale, mode='linear', align_corners=False)

    def forward(self, x):
        x = self.conv_block_up(x)
        x = self.upsample(x)
        return x



class ValidationCallback(Callback):

    def __init__(self, val_x, val_y, fg_num):
        super().__init__()
        self.val_x = val_x.T  # Набор сигналов для валидации
        self.val_y = val_y.T  # Набор движений для валидации
        self.fg_num = fg_num  # Число пальцев

    def on_validation_epoch_end(self, trainer, pl_module):
        with torch.no_grad():
            SIZE = 64
            # SIZE = 256
            bound = self.val_x.shape[0] // SIZE * SIZE

            X_test = self.val_x[:bound]
            y_test = self.val_y[:bound]
            x_batch = torch.from_numpy(X_test).float().to("cuda")

            x_batch = x_batch.T

            x_batch = torch.unsqueeze(x_batch, 0)

            y_hat = pl_module.model(x_batch)[0]  # Running data through the model
            y_hat = y_hat.cpu().detach().numpy()
            STRIDE = 1  # It is possible to validate with stride
            y_prediction = y_hat.T[::int(STRIDE * (DOWNSAMPLE_FS / 100)), :]
            y_prediction = scipy.ndimage.gaussian_filter1d(y_prediction.T,
                                                           sigma=6).T  # Prediction smoothing with Gaussian function

            y_test = y_test[::int(STRIDE * (DOWNSAMPLE_FS / 100)), :]
            np.savez('processed_data.npz', array1=y_prediction, array2=y_test)

            corrs = []

            for roi in range(self.fg_num):
                y_hat = y_prediction[:, roi]
                y_test_roi = y_test[:, roi]
                corr_tmp = corr_metric(y_hat, y_test_roi)  # Correlation сalculation
                corrs.append(corr_tmp)


            corr_mean = np.mean(corrs)
            pl_module.log("corr_mean_val", corr_mean, on_step=False, on_epoch=True, prog_bar=True, logger=True)
            pl_module.log("A", corrs[0], on_step=False, on_epoch=True, prog_bar=True, logger=True)
            pl_module.log("B", corrs[1], on_step=False, on_epoch=True, prog_bar=True, logger=True)
            pl_module.log("C", corrs[2], on_step=False, on_epoch=True, prog_bar=True, logger=True)
            pl_module.log("D", corrs[3], on_step=False, on_epoch=True, prog_bar=True, logger=True)
            pl_module.log("E", corrs[4], on_step=False, on_epoch=True, prog_bar=True, logger=True)
            # wandb.log({"corr_mean_val" : corr_mean })



class TestCallback:


    def __init__(self, val_x, val_y, fg_num):
        super().__init__()
        self.val_x = val_x.T
        self.val_y = val_y.T
        self.fg_num = fg_num

    def test(self, pl_module):
        with torch.no_grad():
            SIZE = 64
            bound = self.val_x.shape[0] // SIZE * SIZE

            X_test = self.val_x[:bound]
            y_test = self.val_y[:bound]
            x_batch = torch.from_numpy(X_test).float() .to("cuda")

            x_batch = x_batch.T

            x_batch = torch.unsqueeze(x_batch, 0)

            y_hat = pl_module.model(x_batch)[0]
            y_hat = y_hat.cpu().detach().numpy()
            STRIDE = 1
            y_prediction = y_hat.T[::int(STRIDE * (DOWNSAMPLE_FS / 100)), :]
            y_prediction = scipy.ndimage.gaussian_filter1d(y_prediction.T, sigma=1).T

            y_test = y_test[::int(STRIDE * (DOWNSAMPLE_FS / 100)), :]

#            np.save(f"{pathlib.Path().resolve()}/res_npy/prediction2.npy", y_prediction)
#            np.save(f"{pathlib.Path().resolve()}/res_npy/true2.npy", y_test)

            h, w = self.fg_num // 2, self.fg_num - self.fg_num // 2
            fig, ax = plt.subplots(h, w, figsize=(h * 35, w * 6), sharex=True, sharey=True)
            #np.savez('processed_data.npz', array1=y_prediction, array2=y_test)
            corrs = []

            for roi in range(self.fg_num):
                y_hat = y_prediction[:, roi]
                y_test_roi = y_test[:, roi]
                corr_tmp = corr_metric(y_hat, y_test_roi)
                corrs.append(corr_tmp)
                axi = ax.flat[roi]
                axi.plot(y_hat, label='prediction')
                axi.plot(y_test_roi, label='true')

                axi.set_title("RoI {}_corr {:.2f}".format(roi, corr_tmp))

            corr_mean = np.mean(corrs)

            plotly_fig = tls.mpl_to_plotly(fig)  # Converting matplotlib image to plotly
            print("corr_mean_val",corr_mean)
            plotly_fig.write_html("res.html")  # Writing the interactive visualization to an html file


class UnetPlusPlus(nn.Module):
    def __init__(self, num_classes, deep_supervision=False):
        super(UnetPlusPlus, self).__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.filters = [32, 64, 128, 256]
        self.spatial_reduce = ConvBlock(2480, 32, kernel_size=3,stride=1)  # Dimensionality reduction

        #self.CONV3_1 = ContinusParalleConv(512 * 2, 512, pre_Batch_Norm=True)

        #self.CONV2_2 = ContinusParalleConv(256 * 3, 256, pre_Batch_Norm=True)
        #self.CONV2_1 = ContinusParalleConv(128 * 2, 128, pre_Batch_Norm=True)

        #self.CONV1_1 = ContinusParalleConv(64 * 2, 64, pre_Batch_Norm=True)
        #self.CONV1_2 = ContinusParalleConv(64 * 3, 64, pre_Batch_Norm=True)
        #self.CONV1_3 = ContinusParalleConv(128 * 4, 128, pre_Batch_Norm=True)

        #self.CONV0_1 = UpConvBlock(scale=2,in_channels=80,out_channels=40,kernel_size=7)
        #self.CONV0_2 = ConvBlock(in_channels=128,out_channels=32,stride=1,kernel_size=7)
        self.CONV0_3 = ConvBlock_up(in_channels=128,out_channels=32,stride=1,kernel_size=7)
        #self.CONV0_4 = ContinusParalleConv(64 * 5, 64, pre_Batch_Norm=True)

        #self.stage_0 = ContinusParalleConv(40, 32, pre_Batch_Norm=False)
        self.stage_1 = ConvBlock(in_channels=32,out_channels=64,stride=2,kernel_size=7)
        self.stage_2 = ConvBlock(in_channels=64,out_channels=128,stride=2,kernel_size=7)
        self.stage_3 = ConvBlock(in_channels=128,out_channels=256,stride=2,kernel_size=7)
        #self.stage_4 = ContinusParalleConv(512, 1024, pre_Batch_Norm=False)

        #self.upsample_3_1 = nn.ConvTranspose2d(in_channels=1024, out_channels=512, kernel_size=4, stride=2, padding=1)

        self.upsample_2_1 = UpConvBlock(scale=2,in_channels=256,out_channels=128,kernel_size=7)
        #self.upsample_2_2 = nn.ConvTranspose2d(in_channels=512, out_channels=256, kernel_size=4, stride=2, padding=1)

        self.upsample_1_1 = UpConvBlock(scale=2,in_channels=128,out_channels=64,kernel_size=7)
        #self.upsample_1_2 = UpConvBlock(scale=2,in_channels=256,out_channels=64,kernel_size=7)
        self.upsample_1_2 = UpConvBlock(scale=2, in_channels=128, out_channels=64, kernel_size=7)
        #self.upsample_1_3 = nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1)

        self.upsample_0_1 = UpConvBlock(scale=2,in_channels=64,out_channels=32,kernel_size=7)
        #self.upsample_0_2 = UpConvBlock(scale=2,in_channels=128,out_channels=32,kernel_size=7)
        self.upsample_0_2 = UpConvBlock(scale=2,in_channels=64,out_channels=32,kernel_size=7)

        self.upsample_0_3 = UpConvBlock(scale=2,in_channels=64,out_channels=32,kernel_size=7)
        #self.upsample_0_4 = nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1)

        self.final_super_0_3 = nn.Conv1d(32, 5, kernel_size=1,
                                     padding='same')  # final 1x1 conv
        #self.final_super_0_4 = nn.Sequential(
         #   nn.BatchNorm2d(64),
          #  nn.ReLU(),
           # nn.Conv2d(64, self.num_classes, 3, padding=1),
        #)

    def forward(self, x):
        batch, elec, n_freq, time = x.shape
        x = x.reshape(batch, -1, time)  # flatten the input
        x_0_0 = self.spatial_reduce(x)
        x_1_0 = self.stage_1(x_0_0)
        x_2_0 = self.stage_2(x_1_0)
        x_3_0 = self.stage_3(x_2_0)

        x_0_1 = self.upsample_0_1(x_1_0)
        #x_Out_1 = self.CONV0_1(torch.cat([x_0_0,x_0_1],dim=1))

        x_1_1 = self.upsample_1_1(x_2_0)

        x_2_1 = self.upsample_2_1(x_3_0)

        # x_1_2 = self.upsample_1_2(torch.cat([x_2_0,x_2_1],dim=1))
        x_1_2 = self.upsample_1_2(x_2_1)

        #x_0_2 = self.upsample_0_2(torch.cat([x_1_0,x_1_1],dim=1))
        x_0_2 = self.upsample_0_2(x_1_1)
        #x_Out_2 = self.CONV0_2(torch.cat([x_0_0,x_0_1,x_0_2],dim=1))

        #x_0_3 = self.upsample_0_3(torch.cat([x_1_0,x_1_1,x_1_2],dim=1))
        x_0_3 = self.upsample_0_3( x_1_2)

        x_Out_3 = self.CONV0_3(torch.cat([x_0_0,x_0_1,x_0_2,x_0_3],dim=1))

        x_output = self.final_super_0_3(x_Out_3)

        #np.savez('encoder_data.npz', array1=x_0_0.cpu().detach().numpy(), array2=x_1_0.cpu().detach().numpy(),array3=x_2_0.cpu().detach().numpy(),array4=x_3_0.cpu().detach().numpy())

        #np.savez('decoder_data.npz', array1=x_0_1.cpu().detach().numpy(), array2=x_1_1.cpu().detach().numpy(),
         #        array3=x_0_2.cpu().detach().numpy(), array4=x_2_1.cpu().detach().numpy(),
          #       array5=x_1_2.cpu().detach().numpy(), array6=x_0_3.cpu().detach().numpy(),
           #      array7=x_output.cpu().detach().numpy())

        #x_0_4 = torch.cat([self.upsample_0_4(x_1_3), x_0_0, x_0_1, x_0_2, x_0_3], 1)
        #x_0_4 = self.CONV0_4(x_0_4)

        if self.deep_supervision:
            #out_put1 = self.final_super_0_1(x_Out_1)
            #out_put2 = self.final_super_0_2(x_Out_2)
            out_put3 = self.final_super_0_3(x_Out_3)
            #out_put4 = self.final_super_0_4(x_0_4)
           # return [out_put1, out_put2, out_put3]
        else:
            return x_output

SAMPLE_LEN = 256  # Window size
finger_num = 5  # Number of fingers

deep_supervision = False
model = UnetPlusPlus(num_classes=5, deep_supervision=deep_supervision).to("cuda:0")

lighning_wrapper = BaseEcogFingerflexModel(model)  # Wrapping in pytorch-lightning class

dm = DeepFingerNetDatamodule(sample_len=SAMPLE_LEN, add_name='')
#print(summary(model, torch.zeros(4, CHANNELS_NUM, WAVELET_NUM, SAMPLE_LEN)#.to("cuda:0"),
       # show_input=True))# Model structure output

def load_data(ecog_data_path, fingerflex_data_path):
    ecog_data = np.load(ecog_data_path)
    fingerflex_data = np.load(fingerflex_data_path)
    return ecog_data, fingerflex_data

def main():
    ### TO TRAIN ###

    if TYPE == "train":
        SAVE_PATH = f'E:/Phd Projects/DeepFingerNet/BCIIV_Dataset/data/'
        ecog_data_val, fingerflex_data_val = load_data(f"{SAVE_PATH}/val/ecog_data_1_300Hz.npy",
                                                       f"{SAVE_PATH}/val/fingerflex_data_1_300Hz.npy")


        checkpoint_callback = ModelCheckpoint(  # Initializing a callback to save model checkpoints
            save_top_k=2,
            monitor="corr_mean_val",
            mode="max",
            dirpath="checkpoints",
            filename="upp-s1-256-{epoch:02d}-{corr_mean_val}",
        )
        logger = CSVLogger(save_dir="logs", name="my_experiment", version='S1_test_skip_connection_3')
        # The Trainer class encapsulates the interaction of model, data and logger
        trainer = Trainer(accelerator='gpu', max_epochs=20,logger=logger,
                          callbacks=[ValidationCallback(ecog_data_val,
                                                        fingerflex_data_val,
                                                        finger_num),
                                     checkpoint_callback])
        trainer.fit(lighning_wrapper, dm)  # Model training process

    elif TYPE == "test":
        ### TO TEST ###
        SAVE_PATH = f'E:\project report\data/'
        ecog_data_val, fingerflex_data_val = load_data(f"{SAVE_PATH}/val/ecog_data.npy",
                                                       f"{SAVE_PATH}/val/fingerflex_data.npy")
        #set_seed(1500)
        trained_model = BaseEcogFingerflexModel.load_from_checkpoint(
            checkpoint_path= model_to_test,
            model=UnetPlusPlus(num_classes=5, deep_supervision=deep_supervision).to('cuda'))
        test_callback = TestCallback(ecog_data_val, fingerflex_data_val, finger_num)

        test_callback.test(trained_model)  # Testing


if __name__ == "__main__":
    main()



