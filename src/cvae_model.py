import torch
import torch.nn as nn
import numpy as np
import pytorch_lightning as pl

from cvae_coder import Encoder, Decoder
import plots as plt
import utilities as ut
from blocks import CNNblock21, CNNblock22, CNNblock32
from vae_loss import VAELoss


class Model(pl.LightningModule):
    def __init__(
            self,
            list_attr: list = [],
            in_dim: list = [200, 200],
            batch_size: int = 128,
            n_samples: int = 61000,

            epochs: int = 10,
            lr: float = 5e-4,

            eval_err: bool = True,
            eval_de: bool = True,
            eval_mix: bool = False,
            n_gen: int = 1,
            n_best: int = 0,

            log_likelihood: bool = False,
            rel_loss: bool = True,
            lambda_x: float = 1.0,
            lambda_w: float = 1.0,
            lambda_g: float = 1e-2,

            lambda_d: float = 0.0,
            de_sleep: int = 0,
            de_transition: int = 50,

            lambda_k: float = 1e-3,
            kl_x: int = 4,
            kl_steps: int = 0,

            weight_decay_w: float = 1e-3,
            weight_decay_x: float = 1e-2,
            drop_w: float = 5e-3,
            drop_x: float = 5e-3,

            radii_filter: list = [0.015, 0.03],
            avg_xffn: bool = True,
            dec_loss: bool = True,
            n_cnn_fft_blocks: int = 2,
            fft_dim: int = 40,

            design: str = 'regular',
            z_dim: int = 128,
            block_str: str = '21',

            slice_dim: int = 11,
            slices_n: int = 4,
            slice_zffn: bool = False,
            slice_xffn: bool = True,

            enc_zffn_norm: bool = True,
            enc_xffn_norm: bool = False,
            dec_cnn_norm: bool = False,
    ):

        super().__init__()
        print('\nbuild cvae model...')

        # safe general info
        self.batch_size = batch_size

        # evaluate parameters
        self.eval_err = eval_err
        self.eval_de = eval_de
        self.eval_mix = eval_mix
        self.n_gen = n_gen
        self.n_best = n_best

        # loss params
        self.log_likelihood = log_likelihood
        self.rel_loss = rel_loss
        self.lambda_x = lambda_x
        self.lambda_d = lambda_d
        self.de_sleep = de_sleep
        self.de_transition = de_transition

        # optim parameter
        self.optim = torch.optim.Adam
        self.lr = lr
        self.epochs = epochs
        wd_scale = np.sqrt(batch_size / (0.8 * n_samples * epochs + 1e-16))
        self.lambda_wd_w = weight_decay_w * wd_scale
        self.lambda_wd_x = weight_decay_x * wd_scale

        # conditionality parameter
        self.list_attr = list_attr
        self.num_attr = len(self.list_attr)

        # image decomposition parameter
        self.radii_filter = radii_filter
        self.n_bands = len(radii_filter) + 1
        self.in_dim = in_dim

        # cnn_fft cnn parameter
        self.do_cnn_fft = n_cnn_fft_blocks > 0
        self.fft_dim = fft_dim

        # fixed parameters
        stride = 1
        pad = 1

        # get parameters necessary to build encoder and decoder
        arch_par = self.get_layers(architecture=design)
        n_ffn_blocks, _, ffn_dim = arch_par[0]
        n_cnn_blocks, kernel, max_pool = arch_par[1]

        latent_dim = z_dim
        self.latent_dim = latent_dim
        assert max_pool > 1, 'Max pool is not reducing size of panels!'
        block, get_cnn_par = self.get_cnn_block(block_str)
        cnn_dims, dec_pad, out_pad = self.get_cnn_dims(n_cnn_blocks, max_pool, kernel, get_cnn_par, stride=stride,
                                                       pad=pad)

        # adjust channels according to n_bands
        cnn_dims[:, 0] *= self.n_bands

        # set model values for Coder computation
        self.cnn_dims = cnn_dims
        in_dim_ffn = np.prod(cnn_dims[-1])
        self.ffn_dims = [in_dim_ffn] + [ffn_dim for i in range(n_ffn_blocks - 2)] + [
            (latent_dim, latent_dim, self.num_attr)]

        self.encoder = Encoder(
            cnn_dims, block,
            n_bands=self.n_bands,
            n_cnn_blocks=n_cnn_blocks,
            kernel=kernel,
            max_pool=max_pool,
            pads=[pad] * n_cnn_blocks,
            stride=stride,
            out_pads=[0] * n_cnn_blocks,
            n_ffn_blocks=n_ffn_blocks,
            layer_size=ffn_dim,
            z_dim=latent_dim,
            x_dim=self.num_attr,
            slice_dim=slice_dim,
            n_slices=slices_n,
            slice_zffn=slice_zffn,
            slice_xffn=slice_xffn,
            drop_w=drop_w,
            drop_x=drop_x,
            cnn_norm=True,
            zffn_norm=enc_zffn_norm,
            xffn_norm=enc_xffn_norm,
            red_xfft=avg_xffn,
            n_cnn_fft_blocks=n_cnn_fft_blocks,
            fft_dim=self.fft_dim
        )

        self.decoder = Decoder(
            cnn_dims, block,
            n_bands=self.n_bands,
            n_cnn_blocks=n_cnn_blocks,
            kernel=kernel,
            max_pool=max_pool,
            pads=dec_pad,
            stride=stride,
            out_pads=out_pad,
            n_ffn_blocks=n_ffn_blocks,
            layer_size=ffn_dim,
            z_dim=latent_dim,
            x_dim=self.num_attr,
            w_drop=drop_w,
            cnn_norm=dec_cnn_norm,
            ffn_norm=True
        )

        # compute vae loss class
        self.vae_loss_module = VAELoss(self.encoder, self.decoder,
                                       lambda_w,
                                       lambda_g,
                                       lambda_k,
                                       lambda_x,
                                       log_likelihood,
                                       rel_loss,
                                       kl_x,
                                       kl_steps,
                                       dec_loss,
                                       in_dim,
                                       self.n_bands,
                                       )
        self.save_hyperparameters()

    def configure_optimizers(self):
        """
        This long function is unfortunately doing something very simple and is being very defensive:
        We are separating out all parameters of the model into two buckets: those that will experience
        weight decay for regularization and those that won't (biases, and layernorm/embedding weights).
        We are then returning the PyTorch optimizer object.
        """

        # separate out all parameters to those that will and won't experience regularizing weight decay
        decay, decay_xffn, no_decay, no_grad = set(), set(), set(), set()
        whitelist_weight = (nn.Conv2d, nn.ConvTranspose2d, torch.nn.Linear,)
        whitelist_weight_xffn = (torch.nn.Linear,)
        blacklist_weight = (nn.MaxPool2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.Dropout,)
        for c, coder in self.named_children():
            for n, net in coder.named_children():
                if n == 'slicer' or net is None:
                    continue
                for b, block in net.named_children():
                    for m, module in block.named_children():
                        for p, par in module.named_parameters():
                            fpn = '%s.%s.%s.%s.%s' % (c, n, b, m, p)  # full param name

                            if not par.requires_grad:
                                no_grad.add(fpn)
                            elif p.endswith('bias'):
                                # all biases will not be decayed
                                no_decay.add(fpn)
                            elif p.endswith('weight') and n == 'xffn' and isinstance(module, whitelist_weight_xffn):
                                # weights of whitelist modules will be weight decayed
                                decay_xffn.add(fpn)
                            elif p.endswith('weight') and isinstance(module, whitelist_weight):
                                # weights of whitelist modules will be weight decayed
                                decay.add(fpn)
                            elif p.endswith('weight') and isinstance(module, blacklist_weight):
                                # weights of blacklist modules will NOT be weight decayed
                                no_decay.add(fpn)

        # special case the position embedding parameter in the root GPT module as not decayed
        # no_decay.add('pos_emb')

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & decay_xffn & no_decay & no_grad
        union_params = decay | decay_xffn | no_decay | no_grad
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert len(
            param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params),)

        # create the pytorch optimizer object
        # filter(lambda p: p.requires_grad, )
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay_w": self.lambda_wd_w},
            {"params": [param_dict[pn] for pn in sorted(list(decay_xffn))], "weight_decay_x": self.lambda_wd_x},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "no_weight_decay": 0.0},
        ]
        optimizer = self.optim(optim_groups, lr=self.lr)
        return optimizer

    def training_step(self, batch, batch_idx):
        w, x = batch
        w_in = w.reshape(-1, self.in_dim[0], self.in_dim[1])

        # compute loss and get the corresponding metrics
        loss, loss_dict = self.compute_loss(w_in, x)

        # adjust loss dict and log the various losses
        loss_dict = {'train/' + k: v for k, v in loss_dict.items()}
        [self.log(k, v) for k, v in loss_dict.items()]
        return loss

    def validation_step(self, batch, batch_idx):
        w, x = batch
        w = w.reshape(-1, self.in_dim[0], self.in_dim[1])

        # reconstruct image and pass it to loss function
        loss, loss_dict = self.compute_loss(w, x)
        loss_dict = {'val/' + k: v for k, v in loss_dict.items()}

        # evaluate error over batch
        if self.eval_err:
            err_dict = self.evaluate_error(w, x)
            loss_dict.update(err_dict)

        # evaluate design error over batch
        if self.eval_de:
            de_dict = self.evaluate_de(x, n_gen=self.n_gen, n_best=self.n_best)
            loss_dict.update(de_dict)

        # evaluate mixed error
        if self.eval_mix and self.eval_err and self.eval_de:
            loss_dict['error/mix'] = loss_dict['error/tot'] + 0.25 * loss_dict['design/err']

        # log the various losses
        [self.log(k, v) for k, v in loss_dict.items()]
        return loss_dict

    def test_step(self, batch, batch_idx):
        w, x = batch
        w = w.reshape(-1, self.in_dim[0], self.in_dim[1])

        # reconstruct image and pass it to loss function
        loss, loss_dict = self.compute_loss(w, x)

        # evaluate error over batch
        if self.eval_err:
            err_dict = self.evaluate_error(w, x)
            loss_dict.update(err_dict)

        # evaluate design error over batch
        if self.eval_de:
            de_dict = self.evaluate_de(x, n_gen=self.n_gen, n_best=self.n_best)
            loss_dict.update(de_dict)

        # evaluate mixed error
        if self.eval_mix and self.eval_err and self.eval_de:
            loss_dict['error/mix'] = loss_dict['error/tot'] + 0.25 * loss_dict['design/err']

        # log the various losses
        loss_dict = {'test/' + k: v for k, v in loss_dict.items()}
        [self.log(k, v) for k, v in loss_dict.items()]
        return loss_dict

    def second_phase(self, lambda_d, drop_w):
        # the second phase decouples the latent space from the performance attributes
        print('Initiate second phase...')

        # introduce a design error and remove lambda_x
        self.lambda_d = lambda_d
        self.lambda_x = 0

        # reset the dropouts and freeze the x_rec nets
        self.reset_dropouts(p_drop=drop_w)
        self.freeze_nets()

    def validation_epoch_end(self, outputs):
        for key in outputs[0].keys():
            if key[0] == '_':
                continue
            aggreg = torch.stack([x[key] for x in outputs]).mean()
            self.log(key, aggreg)

    def test_epoch_end(self, outputs):
        for key in outputs[0].keys():
            if key[0] == '_':
                continue
            aggreg = torch.stack([x[key] for x in outputs]).mean()
            self.log(key, aggreg)

    def forward(self, w_in, x):
        # decompose image in cnn_fft domain
        w_dec, w_fft = self.apply_ftt(w_in, decompose=self.n_bands > 1, cnn_fft=self.do_cnn_fft)

        # forward pass
        z, x_hat = self.encoder.forward(w_dec, x, w_fft=w_fft)
        w_out_dec = self.decoder.forward(z.reshape((-1, self.latent_dim)), x).tanh()

        # compose output image
        w_out = w_out_dec.sum(dim=1).detach()
        return w_out, x_hat

    def evaluate(self, val_dataloader, train, val, n_gen: int = 1, n_best: int = 1, std: int = 1,
                 weight: int = 10, n_axis: int = 5, yaxis_error: float = 0.25, yaxis_design: float = 0.5):

        data_train = train.dataset.X, train.dataset.y
        data_val = val.dataset.X, val.dataset.y
        self.eval()
        with torch.no_grad():
            # show latent space distribution
            print('\nevaluate latent space...')
            plt.z_mu_std_distribution(val_dataloader, self)
            plt.z_distribution(val_dataloader, self)

            print('reconstruct images...')
            for attr in self.list_attr:
                plt.rec_w_attr_range(data_train, self, attr, self.list_attr, weight=weight, n_axis=n_axis)

            print('reconstruct selected images...')
            plt.combined_error(data_train, self, self.list_attr, weight=weight)
            plt.rec_single(data_train, self, self.list_attr, weight=weight)

            # show relative error on attributes
            print('evaluate attribute losses...')
            self.evaluate_attribute_error(val_dataloader, data_train[1], yaxis=yaxis_error)

            # show generated error vs. attributes
            print('generate panels and compute design error per attribute...')
            self.attribute_design_error(data_val[1], data_train[1], n_gen=n_gen, n_best=n_best, std=std, yaxis=yaxis_design)

    def compute_loss(self, w_in, x):
        mse_loss = nn.MSELoss()
        loss_dict = {}

        # forward pass w
        w_in_dec, w_fft, w_out_dec, x_hat = self.reconstruct(w_in, x)

        # get vae loss
        vae_loss = self.vae_loss_module.forward(w_in_dec, w_fft, w_out_dec, x, loss_dict, self.device)
        # loss_dict['vae_loss'] = vae_loss.detach()

        # get x_hat reconstruction loss
        if self.lambda_x:
            x_loss = mse_loss(x_hat, x)
            x_loss = self.lambda_x * x_loss
            loss_dict['x_loss'] = x_loss.detach()
        else:
            x_loss = 0

        # get design loss
        awake = max(self.current_epoch - self.de_sleep + 1, 0)
        if awake and self.lambda_d:
            design_err = mse_loss(self.get_x_hat(self.generate(x)[0][0]), x)
            d_loss = design_err * self.lambda_d * min(awake / self.de_transition, 1)
            loss_dict['d_loss'] = d_loss.detach()
        else:
            d_loss = 0

        # total loss
        total_loss = vae_loss + x_loss + d_loss
        loss_dict['loss'] = total_loss.detach()
        return total_loss, loss_dict

    def evaluate_error(self, w_in, x):

        # forward pass
        w_out, x_hat = self.forward(w_in, x)

        # compute test loss
        w_loss = (w_out - w_in.reshape(w_out.size())).abs().mean()
        x_loss = (x_hat - x).abs().mean()

        # average out losses over k batches and return
        w_loss = w_loss.mean()
        x_loss = x_loss.mean()
        total = w_loss + x_loss

        eval_dict = {'error/tot': total, 'error/w': w_loss, 'error/x': x_loss}
        return eval_dict

    def evaluate_de(self, x_batch: torch.Tensor, n_gen: int = 1, n_best: int = 0, std: int = 1):
        de_dict = {}

        # generate panels
        w_gen, _ = self.generate(x_batch, n_gen=n_gen, std=std)

        # compute x_gen_hat and estimate design error
        est_design_err = torch.empty((n_gen, len(x_batch), self.num_attr))
        for i in range(n_gen):
            x_gen_hat = self.get_x_hat(w_gen[i])
            est_design_err[i] = torch.sub(x_gen_hat, x_batch).abs()
        est_design_err = est_design_err.mean(dim=-1)

        # add DE/error to dict in all cases
        de_dict['design/err'] = est_design_err[0].mean()

        # add DE/average to dict
        if n_gen > 1:
            de_dict[f'design/err({n_gen})'] = est_design_err.mean()

        # add DE/best to dict
        if n_best > 0:
            de_sorted, _ = est_design_err.sort(dim=0)
            de_dict[f'design/err({n_best}/{n_gen})'] = de_sorted[:n_best].mean()
        return de_dict

    def evaluate_attribute_error(self, val_dataloader, x_train, yaxis=0.25,
                                 data_module = None, flag_unnorm = False):
        # iterate over k batches
        w_diff_list, x_diff_list, x_list = [], [], []
        for k, (w, x) in enumerate(val_dataloader):

            # skip last batch
            if k == len(val_dataloader) - 1:
                continue

            # forward pass
            w_out, x_hat = self.forward(w, x)

            # calculate w_diff and x_diff
            w_diff = (w_out - w.reshape(w_out.size())).abs().mean(dim=(-2, -1))
            if (data_module is not None) and flag_unnorm:
                _, x_hat = data_module.unnormalize(data_module.x_val[:3], x_hat.reshape(-1,self.num_attr))
                _, x = data_module.unnormalize(data_module.x_val[:3], x.reshape(-1,self.num_attr))
            x_diff = (x_hat - x)

            # add results to list
            w_diff_list.append(w_diff.cpu().detach().numpy())
            x_diff_list.append(x_diff.cpu().detach().numpy())
            x_list.append(x.cpu().detach().numpy())
        w_diff = np.asarray(w_diff_list).flatten()
        x_diff = np.asarray(x_diff_list).reshape((-1, self.num_attr))
        x_test = np.asarray(x_list).reshape((-1, self.num_attr))

        if (data_module is not None) and flag_unnorm:
            _, x_test = data_module.unnormalize(data_module.x_val[:3], x_test.reshape(-1,self.num_attr))
            _, x_train = data_module.unnormalize(data_module.x_val[:3], x_train.reshape(-1,self.num_attr))
        plt.attribute_errors(w_diff, x_diff, x_test, x_train, self.list_attr, yaxis=yaxis)
        return w_diff, x_diff, x_test

    def validate(self, x, train_x, n_gen: int = 1, std: int = 1, n_best: int = 1, n_exotic: int = 3, landscape: bool=False,
                 flag_mesh: bool=True):
        self.eval()
        x = x.reshape((-1, self.num_attr))

        # generate panels
        w_gen, z = self.generate(x, n_gen=n_gen, std=std)

        # compute x_gen_hat and estimate design error
        est_design_err = torch.empty((n_gen, self.num_attr))
        x_gen_hat = torch.empty((n_gen, self.num_attr))
        for i in range(n_gen):
            x_gen_hat[i] = self.get_x_hat(w_gen[i])
            est_design_err[i] = torch.sub(x_gen_hat[i], x).abs()
        print('avg design error:', est_design_err.mean())

        # get exotic panel range
        exotic_score = (w_gen - w_gen.mean(dim=(-2, -1)).reshape(-1, 1, 1)).abs().mean(dim=(-2, -1))
        _, exotic_sorted_ids = exotic_score.sort()
        steps = torch.linspace(0, n_gen-1, n_exotic).int()
        exotic_ids = exotic_sorted_ids[steps.numpy().tolist()]

        # continuous?

        # get the n best generated panels
        mean_design_err = est_design_err.mean(dim=1)
        _, indices = mean_design_err.sort()
        best_ids = indices[:n_best]

        # plot x_gen_hat distribution over x, and the n best design errors
        plt.x_gen_hat_density(x, x_gen_hat, self.list_attr, train_x)

        if n_best > 0:
            plt.design_error(x.flatten(), w_gen[best_ids], x_gen_hat[best_ids], mean_design_err[best_ids])
            if flag_mesh:
                plt.mesh3d(w_gen[best_ids], 200, square=False)
        if n_exotic > 0:
            print(mean_design_err[exotic_ids])
            # plt.design_error(x.flatten(), w_gen[exotic_ids], x_gen_hat[exotic_ids], mean_design_err[exotic_ids])
            if flag_mesh:
                plt.mesh3d(w_gen[exotic_ids], 200, square=False)
        if landscape:
            plt.mesh3d(w_gen, 200, square=True)
    
    def attribute_design_error(self, x_val, x_train, n_gen: int = 1, n_best: int = 1, std: int = 1, yaxis: float = 0.8,
                               attribs_ch = [], data_module = None, flag_unnorm = False):
        
        if not len(attribs_ch):
            attribs_ch = self.list_attr
            
        # This is simply because we have repeated values of performance attributes
        # due to the patching of the panels
        x_train = x_train.unique(dim = 0)
        x_val = x_val.unique(dim = 0)
        
        de = np.empty((len(x_val), 2, self.num_attr))
        
        ids_att = self._ids_attrib(attribs_ch)
                
        # iterate over requested attributes
        for i, x in enumerate(x_val):
            # generate panels
            w_gen, z = self.generate(x.reshape(-1, self.num_attr), n_gen=n_gen, std=std)
                
            # compute x_gen_hat and estimate design error
            if n_gen > self.batch_size:
                est_design_err = torch.empty((n_gen, self.num_attr))

                # split n_gen in batch size pieces if too large
                for i in range(n_gen // self.batch_size):
                    self.decoder.forward(z[i], x)
                    x_gen_hat = self.get_x_hat(w_gen[i * self.batch_size: (i + 1) * self.batch_size])
                    est_design_err[i * self.batch_size: (i + 1) * self.batch_size] = torch.sub(x_gen_hat, x).abs()
                x_gen_hat = self.get_x_hat(w_gen[(i + 1) * self.batch_size:])
                if (data_module is not None) and flag_unnorm:
                    _, x_gen_hat = data_module.unnormalize(data_module.x_val[:3], x_gen_hat.reshape(-1,self.num_attr))
                    _, x = data_module.unnormalize(data_module.x_val[:3], x.reshape(-1,self.num_attr))
                est_design_err[(i + 1) * self.batch_size:] = torch.sub(x_gen_hat, x).abs()
            else:
                x_gen_hat = self.get_x_hat(w_gen)
                if (data_module is not None) and flag_unnorm:
                    _, x_gen_hat = data_module.unnormalize(data_module.x_val[:3], x_gen_hat.reshape(-1,self.num_attr))
                    _, x = data_module.unnormalize(data_module.x_val[:3], x.reshape(-1,self.num_attr))                
                est_design_err = torch.sub(x_gen_hat, x).abs()

            # compute average design error
            de[i, 0] = est_design_err.mean(dim=0).cpu().detach().numpy()

            # compute avg of n best design errors
            _, ids = est_design_err[:,ids_att].mean(dim=1).sort()
            de[i, 1] = est_design_err[ids[:n_best]].mean(dim=0).cpu().detach().numpy()
        
        if (data_module is not None) and flag_unnorm:
            _, x_val = data_module.unnormalize(data_module.x_val[:3], x_val.reshape(-1,self.num_attr))
            _, x_train = data_module.unnormalize(data_module.x_val[:3], x_train.reshape(-1,self.num_attr))                       
        plt.relative_design_error(de, x_val, x_train, self.list_attr, n_gen=n_gen, 
                                  n_best=n_best, yaxis=yaxis, ids_attrib=ids_att)


    def generate(self, x, n_gen: int = 1, std: int = 1):
        if len(x) == 1:
            z = torch.normal(torch.zeros((n_gen, self.latent_dim), device=self.device),
                             torch.ones((n_gen, self.latent_dim), device=self.device) * std)
            x = x.repeat(n_gen, 1)
            w_gen_dec = self.decoder.forward(z, x)
        else:
            z = torch.normal(torch.zeros((n_gen, len(x), self.latent_dim), device=self.device),
                             torch.ones((n_gen, len(x), self.latent_dim), device=self.device) * std)

            # iterate over n_gen
            w_gen_dec = torch.empty(n_gen, len(x), self.n_bands, self.in_dim[0], self.in_dim[1], device=self.device)
            for i in range(n_gen):
                # generate images
                w_gen_dec[i] = self.decoder.forward(z[i], x)

        # compose output image
        w_out = w_gen_dec.sum(dim=-3)
        return w_out, z
    
    def generate_allparallel(self, x, n_gen: int = 1, std: int = 1):

        z = torch.normal(torch.zeros((n_gen * len(x), self.latent_dim), device=self.device),
                            torch.ones((n_gen * len(x), self.latent_dim), device=self.device) * std)

        # iterate over n_gen
        w_gen_dec = torch.empty(n_gen * len(x), self.n_bands, self.in_dim[0], self.in_dim[1], device=self.device)
        x = x.repeat(n_gen, 1)
        w_gen_dec = self.decoder.forward(z, x)

        # compose output image
        w_out = w_gen_dec.sum(dim=-3)
        return w_out, z, x   
    
    def generate_best(self, x_batch: torch.Tensor, n_gen: int = 1, n_best: int = 10, attribs_ch = [], std: int = 1):
        """
        This function additionally returns the best designs, to be used for example
        for the interactive exploration
        """
        if not len(attribs_ch):
            attribs_ch = self.list_attr        

        ids_att = self._ids_attrib(attribs_ch)
            
        de_dict = {}

        # generate panels
        w_gen, _, x_batch = self.generate_allparallel(x_batch, n_gen=n_gen, std=std)

        # compute x_gen_hat and estimate design error
        x_gen_hat = self.get_x_hat(w_gen)
        est_design_err = torch.sub(x_gen_hat, x_batch).abs()
        est_design_err = est_design_err[:,ids_att].mean(dim=-1)

        # add DE/average to dict
        if n_gen > 1:
            de_dict[f'design/err({len(x_batch)})'] = est_design_err.mean().cpu().detach().numpy()

        # add DE/best to dict
        if n_best > 0:
            de_sorted, ind_sort = est_design_err.sort(dim=0)
            de_dict[f'design/err({n_best}/{len(x_batch)})'] = de_sorted[:n_best].mean().cpu().detach().numpy()
            return self._cdn(w_gen[ind_sort[:n_best]]), self._cdn(x_gen_hat[ind_sort[:n_best]]), de_dict
        else:
            return self._cdn(w_gen), self._cdn(x_gen_hat), de_dict

    def apply_ftt(self, w_in, decompose=False, cnn_fft=False):
        w_in = w_in.reshape((-1, 1, self.in_dim[0], self.in_dim[1]))

        if decompose:
            # transform image into cnn_fft domain and get filters
            w_fft = torch.fft.fftshift(torch.fft.fft2(w_in))
            filters = ut.filters_torch(self.in_dim, self.radii_filter)

            # decompose image and transform back into real domain
            w_dec = torch.empty((len(w_in), self.n_bands, self.in_dim[0], self.in_dim[1]), device=self.device)
            for band_n in range(self.n_bands):
                w_dec[:, band_n] = torch.real(ut.all_transf_fft(filters[band_n], w_fft)).reshape(
                    (len(w_in), self.in_dim[0], self.in_dim[1]))
        else:
            w_dec = w_in
            w_fft = None

        # adjust w_fft image if cnn_fft active
        if cnn_fft:
            fft_id1, fft_id2 = int((self.in_dim[0] - self.fft_dim) / 2), int((self.in_dim[0] + self.fft_dim) / 2)
            if w_fft is not None:
                w_fft = w_fft[:, :, fft_id1:fft_id2, fft_id1:fft_id2].abs()
            else:
                w = w_in[:, :, fft_id1:fft_id2, fft_id1:fft_id2]
                w_fft = torch.fft.fftshift(torch.fft.fft2(w)).abs() if self.do_cnn_fft else None
        else:
            w_fft = None
        return w_dec, w_fft

    def reconstruct(self, w_in, x):
        # decompose image in cnn_fft domain
        w_dec, w_fft = self.apply_ftt(w_in, decompose=self.n_bands > 1, cnn_fft=self.do_cnn_fft)

        # forward pass
        z, x_hat = self.encoder.forward(w_dec, x, w_fft=w_fft)
        w_out_dec = self.decoder.forward(z, x).tanh()

        return w_dec, w_fft, w_out_dec, x_hat

    def get_latent_distribution(self, w_in, x):
        # decompose image in cnn_fft domain
        w_dec, _ = self.apply_ftt(w_in, decompose=self.n_bands > 1, cnn_fft=False)

        # get distribution of latent space
        mu, log_var, _ = self.encoder.compute_values(w_dec, x, distribution=True, attribute=False)
        return mu, log_var

    def get_x_hat(self, w_in):
        # decompose image in cnn_fft domain
        w_dec, w_fft = self.apply_ftt(w_in, decompose=self.n_bands > 1, cnn_fft=self.do_cnn_fft)

        # compute x_hat
        _, _, x_hat = self.encoder.compute_values(w_dec, None, w_fft=w_fft, distribution=False, attribute=True)
        return x_hat

    def reset_dropouts(self, p_drop=0):
        for net in (self.encoder.xffn, self.decoder.ffn):
            if net is None:
                continue
            for block in net.children():
                for module in block.children():
                    if isinstance(module, nn.Dropout):
                        module.p = p_drop

    def freeze_nets(self):
        for net in (self.encoder.cnn, self.encoder.cnn_fft, self.encoder.xffn):
            if net is None:
                continue
            net.eval()
            for block in net.children():
                for module in block.children():
                    if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                        module.affine = False
                        module.track_running_stats = False
                    elif isinstance(module, nn.Dropout):
                        module.p = 0.0
                    for param in module.parameters():
                        param.requires_grad = False

    def get_cnn_dims(self, n_cnn_blocks, max_pool, kernel, get_cnn_par, stride=1, pad=1, dilation=1):
        # initialise lists
        cnn_dims = [((1,) + tuple(self.in_dim))]
        dec_pad, out_pad = [], []

        # get defining values of cnn net
        for n in range(n_cnn_blocks):

            # get cnn_block out dim and transpose kernel + output padding
            out_dim, n_dec_pad = get_cnn_par(cnn_dims[-1][1:], max_pool, k=kernel, s=stride, p=pad, d=dilation)
            dec_pad.append(n_dec_pad[0]), out_pad.append(n_dec_pad[1])

            # set new dims
            if n == 0:
                cnn_dims.append((8,) + out_dim)
            else:
                cnn_dims.append((cnn_dims[-1][0] * 2,) + out_dim)
        return np.array(cnn_dims), dec_pad, out_pad

    def get_layers(self, architecture='simple'):
        # n_ffn_blocks, latent_dim, ffn_dim,
        # n_cnn_blocks, kernel, max_pool

        configs = {'shallow': ((3, 128, 512), (2, 7, 4)),
                   'regular': ((3, 128, 512), (4, 6, 2)),
                   'regular_ffn': ((3, 128, 1024), (4, 6, 2)),
                   'deep': ((4, 128, 1024), (5, 3, 2))}
        return configs[architecture]

    def get_cnn_block(self, typo):
        if typo == '21':
            return CNNblock21, ut.get_cnn_dims21
        if typo == '22':
            return CNNblock22, ut.get_cnn_dims22
        if typo == '32':
            return CNNblock32, ut.get_cnn_dims32
        
    def _cdn(self, x):
        return x.cpu().detach().numpy()

    def _ids_attrib(self, attribs_ch):
        # In case we just want the design error for the selected x we condition on
        if len(attribs_ch) < self.num_attr:
            ids_att = []
            for att in attribs_ch:
                if att in self.list_attr:
                    ids_att.append(np.argwhere(np.asarray(self.list_attr) == att).flatten()[0])
            if not len(ids_att):
                ids_att = np.arange(self.num_attr)
        else:
            ids_att = np.arange(self.num_attr)   
        return ids_att    