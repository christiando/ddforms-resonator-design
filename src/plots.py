import torch
import plotly.express as px
import plotly.graph_objs as go
from constants_acoustic import colors, rec_imgs

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import torch.nn.functional as F
import pandas as pd
import wandb
import math

# ++++++++++++++++++++++
# LATENT SPACE
# ++++++++++++++++++++++


def z_mu_std_distribution(batched_data, model):
    means_stds = []

    # get all mu and log_var
    for k, (w, x) in enumerate(batched_data):
        w = w.to(model.device, dtype=torch.float32)
        x = x.to(model.device, dtype=torch.float32)
        mu, log_var = model.get_latent_distribution(w, x)
        std = torch.exp(log_var / 2)

        # compute means and stds
        mean_mu, std_mu = mu.mean().cpu().detach().numpy(), mu.std().cpu().detach().numpy()
        mean_std, std_std = std.mean().cpu().detach().numpy(), std.std().cpu().detach().numpy()
        means_stds.append((mean_mu, std_mu, mean_std, std_std))
    means_stds = np.asarray(means_stds).mean(axis=0)
    mean_mu, std_mu, mean_std, std_std = means_stds

    x_values = np.arange(min(2 * mean_mu, 2 * mean_std, -2), max(2 * mean_mu, 2 * mean_std, 2), 0.01)
    y_values_mu = norm.pdf(x_values, mean_mu, std_mu)
    y_values_sigma = norm.pdf(x_values, mean_std, std_std)

    fig = go.Figure(go.Scatter(x=x_values, y=y_values_mu, name='distr. of mu',
                               line=dict(color=colors['latent']['mu']['main'])))
    fig.add_trace(go.Scatter(x=x_values, y=y_values_sigma, name='distr. of std',
                             line=dict(color=colors['latent']['std']['main'])))
    fig.add_vline(x=0, line_width=3, line_dash="dash", line_color=colors['latent']['mu']['sec'])
    fig.add_vline(x=1, line_width=3, line_dash="dash", line_color=colors['latent']['std']['sec'])
    fig.update_layout(paper_bgcolor="white")
    wandb.log({'Figure Model 01 - Latent Space/general': fig})


def z_distribution(batched_data, model):
    # get x_values
    x_min, x_max = -4, 4
    x_values = np.arange(x_min, x_max, 0.01)

    # get y_values
    y_values_regular = norm.pdf(x_values, loc=0, scale=1)
    y_values_z = np.zeros((len(x_values), model.latent_dim))

    # iterate over batches
    for k, (w, x) in enumerate(batched_data):
        w = w.to(model.device, dtype=torch.float32)
        x = x.to(model.device, dtype=torch.float32)
        mu, log_var = model.get_latent_distribution(w, x)

        # prep mu and stds
        mu = mu.cpu().detach().numpy()
        std = torch.exp(log_var / 2).cpu().detach().numpy()

        # get y_values k and add to y_values_z
        y_values_k = norm.pdf(x_values.reshape((-1, 1, 1)), loc=mu, scale=std)
        y_values_z += y_values_k.mean(axis=1)
    y_values_z /= len(batched_data)

    names = ['z' + str(i) for i in range(model.latent_dim)]
    df = pd.DataFrame(data=y_values_z, index=x_values, columns=names)
    fig = px.line(df, color_discrete_sequence=colors['latent']['single'], title='z_dim={}'.format(model.latent_dim))
    fig.add_trace(go.Scatter(x=x_values, y=y_values_regular, name='standard normal distribution', mode='lines',
                             line=dict(color='orangered', dash='dash', width=4)))
    fig.update_xaxes(title_text='x')
    fig.update_yaxes(title_text='y')
    wandb.log({'Figure Model 01 - Latent Space/separate': fig})


def plotKL_batch(x, zy, py, name=''):
    x = x.cpu().detach().numpy()
    zy = zy.cpu().detach().numpy()
    py = py.cpu().detach().numpy()

    zy += np.sin(4*x)/4 * np.cos(3*x+0.1)/3
    plt.figure(figsize=(8, 6))

    plt.plot([x, x], [zy, py], color='orangered', linewidth=2)
    plt.plot(x, zy, '-o', color='lightgreen', markersize=6, linewidth=3, label='q(z_i|w) over batch', alpha=1)
    plt.plot(x, py, '-o', color='cornflowerblue', markersize=6, linewidth=3, label='prior', alpha=0.75)

    plt.legend()
    plt.show()


def plotKL():
    x_values = torch.arange(-4, 4, 0.1)
    q = torch.distributions.Normal(-0.7, 0.6)
    p = torch.distributions.Normal(0, 1)
    z = q.sample() - 0.2
    zy = q.log_prob(x_values.reshape((-1, 1))).exp().flatten()
    py = p.log_prob(x_values.reshape((-1, 1))).exp().flatten()
    zzy = q.log_prob(z).exp().cpu().detach().numpy()
    zpy = p.log_prob(z).exp().cpu().detach().numpy()

    x = x_values.cpu().detach().numpy()
    zy = zy.cpu().detach().numpy()
    py = py.cpu().detach().numpy()
    z = z.item()

    plt.figure(figsize=(8, 6))
    plt.plot([z, z], [zzy, zpy], color='orangered', label='difference', linewidth=4)
    plt.plot([z, z], [0, zpy], linestyle='dashed', color='lightgrey', linewidth=2)
    plt.plot([z], [0], '-o', color='turquoise', markersize=8, label='z_i')
    plt.plot(x, zy, '-o', color='lightgreen', markersize=6, label='q(z_i|w) over sample', alpha=1, linewidth=3)
    plt.plot(x, py, '-o', color='cornflowerblue', markersize=6, label='prior', alpha=0.75, linewidth=3)

    plt.legend()
    plt.show()


# ++++++++++++++++++++++
# X DENSITY
# ++++++++++++++++++++++


def x_density(attributes, x_data, train_ids, val_ids, test_ids):
    for i, attr in enumerate(attributes):
        # fig = go.Figure()
        fig = add_densities(None, (x_data[train_ids, i], x_data[val_ids, i], x_data[test_ids, i]), attr, ['train', 'val', 'test'], bottom=0.1, top=0.9)
        fig.update_layout(
            title={
                'text': attr,
                'xanchor': 'center',
                'yanchor': 'top'})
        wandb.log({'Figure Data 01: Densities/{}'.format(attr): fig})


def add_densities(fig, data, attr, names, opacity=0.5, bottom=None, top=None):
    for i, split in enumerate(data):
        hist = go.Histogram(x=split, name='{} {} data'.format(attr, names[i]),
                            marker=dict(color=colors['data'][names[i]]),)
        if i == 0 and fig is None:
            fig = go.Figure(data=hist)
        else:
            fig.add_trace(hist)
    fig.update_layout(barmode='overlay', paper_bgcolor="white")
    fig.update_traces(opacity=opacity, histnorm='probability density', bingroup=0.1,
                      selector=dict(type="histogram"))

    # add percentage lines
    if bottom or top:
        x_train = data[0]
        x_sort = x_train[x_train.argsort()]
        if bottom:
            vline_x1 = x_sort[int(bottom * len(x_sort))]
            p = int(bottom*100)
            fig.add_vline(x=vline_x1, line_width=4, line_dash="dash", annotation_text=f'{p}%', line_color='orangered')
        if top:
            vline_x2 = x_sort[int(top * len(x_sort))]
            p = int(top*100)
            fig.add_vline(x=vline_x2, line_width=4, line_dash="dash", annotation_text=f'{p}%', line_color='orangered')
    return fig


def x_gen_hat_density(x, x_gen_hat, attributes, x_train):
    x = x.flatten().cpu().detach().numpy()
    x_gen_hat = x_gen_hat.cpu().detach().numpy()

    n_x, n_y = 3, int(np.ceil(len(attributes)/3))
    f, axarr = plt.subplots(n_y, n_x, figsize=(14, 3.5 * n_y))
    for i, attr in enumerate(attributes):
        j = i // n_x
        k = i % n_x

        axarr[j, k].set_title(attr)
        train_bins = int(20 * (x_train[:, i].max() - x_train[:, i].min()) + 1)
        x_gen_bins = int(20 * (x_gen_hat[:, i].max() - x_gen_hat[:, i].min()) + 1)
        # train_bins = 100 if len(x_gen_hat) > 100 else 20
        # x_gen_bins = 100 if len(x_gen_hat) > 100 else 20

        # remove frame
        axarr[j, k].spines['top'].set_visible(False)
        axarr[j, k].spines['right'].set_visible(False)
        # axarr[j, k].spines['bottom'].set_visible(False)
        axarr[j, k].spines['left'].set_visible(False)
        # axarr[j, k].set_xticks([])
        axarr[j, k].set_yticks([])

        # plt.title('{} distribution || {} samples || {} train data imgs'.format(attr, len(x_gen_hat), len(x_train)))
        y1, _, _ = axarr[j, k].hist(x_train[:, i], density=True, bins=train_bins, color='r', alpha=0.5,
                            label="Train data distr.")
        y2, _, _ = axarr[j, k].hist(x_gen_hat[:, i], density=True, bins=x_gen_bins, color='g', alpha=0.5,
                            label="Generated design distr.")
        y_max = max(max(y1), max(y2))
        axarr[j, k].vlines(x[i], 0, y_max, color='b', alpha=0.7, lw=3, label="Value requested")
    # axarr[0, 1].legend(loc='upper right')
    # handles, labels = axarr[0, 0].get_legend_handles_labels()
    # axarr[1, 1].legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0))
    # plt.show()
    # plt.close()


def attribute_errors(w_diff, x_diff, x_val, x_train, attributes, n_bins=10, yaxis=0.25):
    # get absolute differences
    w_diff, x_diff = np.abs(w_diff), np.abs(x_diff)

    for i, attr in enumerate(attributes):
        # get x attr and bins
        x_diff_attr = x_diff[:, i]
        x_bins = np.linspace(x_train[:, i].min(), x_train[:, i].max(), n_bins)

        # initialise lists
        x_ids = []
        w_mean, w_conf = [], []
        x_mean, x_conf = [], []
        for j, x_bin in enumerate(x_bins):

            # skip first iteration
            if j == 0:
                continue

            # calculate errors for given bin
            w_errors = w_diff[(x_bins[j - 1] <= x_val[:, i]) & (x_val[:, i] < x_bin)]
            x_errors = x_diff_attr[(x_bins[j - 1] < x_val[:, i]) & (x_val[:, i] < x_bin)]
            x_ids.append(x_bins[j - 1] + (x_bin - x_bins[j - 1]) / 2)

            # check for empty lists
            if len(w_errors) == 0:
                w_mean.append(np.nan), w_conf.append((np.nan, np.nan))
            else:
                w_mean.append(np.mean(w_errors))
                w_conf.append((np.quantile(w_errors, 0.25), np.quantile(w_errors, 0.75))),

            # check for empty lists
            if len(x_errors) == 0:
                x_mean.append(np.nan), x_conf.append((np.nan, np.nan))
            else:
                x_mean.append(np.mean(x_errors))
                x_conf.append((np.quantile(x_errors, 0.25), np.quantile(x_errors, 0.75)))

        # get numpy arrays
        w_mean, x_mean = np.asarray(w_mean), np.asarray(x_mean)
        w_conf, x_conf = np.asarray(w_conf), np.asarray(x_conf)

        # get relative confidence intervals
        w_conf_rel = np.abs(w_conf.transpose() - w_mean)
        x_conf_rel = np.abs(x_conf.transpose() - x_mean)

        # plot densities
        fig = add_densities(None, (x_train[:, i], x_val[:, i]), attr, ['train', 'val'], opacity=0.3, bottom=0.1, top=0.9)

        # plot losses
        offset = 0.005
        fig.add_trace(go.Scatter(x=(np.asarray(x_ids) - offset).tolist(), y=w_mean.tolist(), name='w error',
                                 line=dict(color=colors['w_err']['main']),
                                 error_y=dict(type='data', symmetric=False, array=w_conf_rel[0].tolist(),
                                              arrayminus=w_conf_rel[1].tolist(),
                                              color=colors['w_err']['main']),
                                 marker=dict(color=colors['w_err']['sec']),
                                 yaxis='y2'))
        fig.add_trace(go.Scatter(x=(np.asarray(x_ids) + offset).tolist(), y=x_mean.tolist(), name='x error',
                                 line=dict(color=colors['x_err']['main']),
                                 error_y=dict(type='data', symmetric=False, array=x_conf_rel[0].tolist(),
                                              arrayminus=x_conf_rel[1].tolist(),
                                              color=colors['x_err']['main']),
                                 marker=dict(color=colors['x_err']['sec']),
                                 yaxis='y3'))

        fig.update_traces(line=dict(width=5),
                          marker=dict(size=15,
                                      line=dict(width=2,
                                                color='white')),
                          error_y=dict(thickness=3, width=3),
                          selector=dict(type='scatter'))

        # Set x and y axes title
        fig.update_xaxes(title_text=attr)
        fig.update_layout(yaxis=dict(anchor="x", showgrid=False, zeroline=False, visible=False),
                          yaxis2=dict(anchor="x", overlaying='y', title_text='w error', side='left',
                                      titlefont=dict(color=colors['w_err']['main']), range=[0, yaxis]),
                          yaxis3=dict(anchor="x", overlaying='y', title_text='x error', side='right', range=[0, yaxis],
                                      showgrid=False, zeroline=False, titlefont=dict(color=colors['x_err']['main'])),
                          title={
                              'text': attr,
                              'xanchor': 'center',
                              'yanchor': 'top'}
                          )
        wandb.log({'Figure Model 03 - Errors/{}'.format(attr): fig})


def design_error(x, w_gen, x_gen_hat, mean_est_de):
    w_gen = w_gen.cpu().detach().numpy()
    x = x.cpu().detach().numpy()
    x_gen_hat = x_gen_hat.cpu().detach().numpy()
    mean_est_de = mean_est_de.cpu().detach().numpy()

    # initialise
    # x_rounded = [round(x_attr, 4) for x_attr in x.tolist()]
    f, axarr = plt.subplots(2, 3, figsize=(12, 8))
    for i in range(len(w_gen)):
        axarr[0, i].set_title(f"Panel #{i+1}: design error = {round(float(mean_est_de[i]), 3)}")
        # plt.suptitle(f"Panel #{i+1}: est. design error = {round(float(mean_est_de[i]), 3)}")
        # axarr[0].set_title("z")
        # axarr[0].set_title("w_gen")
        # axarr[1].set_title(f"est. design error = {round(float(mean_est_de[i]), 3)}")

        # z plot
        # x_spacing = np.arange(len(z[i]))
        # my_cmap = plt.get_cmap("cividis")

        # rescale = lambda x: (x - np.min(x_spacing)) / (np.max(x_spacing) - np.min(x_spacing))
        # axarr[0].axhline(0, color='darkgray', lw=1)
        # axarr[0].bar(x_spacing, z[i], color=my_cmap(rescale(x_spacing)), label='z values')

        # w_gen plot
        axarr[0, i].imshow(w_gen[i])

        # est. design error plot
        x_spacing = np.arange(len(x))
        axarr[1, i].axhline(0, color='darkgray', lw=1)
        axarr[1, i].bar(x_spacing - 0.2, x, 0.4, label='x', color='beige')
        axarr[1, i].bar(x_spacing + 0.2, x_gen_hat[i], 0.4, label='x_gen_hat', color='mediumseagreen')
        axarr[1, i].bar(x_spacing + 0.1, x - x_gen_hat[i], 0.2, bottom=x_gen_hat[i], label='est. DE', color='orangered')

        axarr[0, i].set_xticks([])
        axarr[0, i].set_yticks([])
        axarr[0, i].set_xticks([])
        # axarr[1].set_yticks([])

        # remove frame
        axarr[0, i].spines['top'].set_visible(False)
        axarr[0, i].spines['right'].set_visible(False)
        axarr[0, i].spines['bottom'].set_visible(False)
        axarr[0, i].spines['left'].set_visible(False)
        axarr[1, i].spines['top'].set_visible(False)
        axarr[1, i].spines['right'].set_visible(False)
        axarr[1, i].spines['bottom'].set_visible(False)
        axarr[1, i].spines['left'].set_visible(False)
        axarr[1, i].yaxis.tick_right()
    plt.legend(loc='upper right')
    # plt.show()
    # plt.close()


def relative_design_error(design_error, x_val, x_train, attributes, n_bins=10, n_gen=1, n_best=1, yaxis=0.8,
                          ids_attrib = []):
    
    x_train, x_val = x_train.cpu().detach().numpy(), x_val.cpu().detach().numpy()
    if not len(ids_attrib):
        ids_attrib = np.arange(len(attributes)).astype(int)
    
    attributes = np.asarray(attributes)[ids_attrib]
        
    for i, attr in zip(ids_attrib, attributes):
        bins = np.linspace(x_train[:, i].min(), x_train[:, i].max(), n_bins)

        # initialise lists
        x_ids = []
        avg_mean, avg_conf = [], []
        best_mean, best_conf = [], []
        for j, bin in enumerate(bins):

            # skip first iteration
            if j == 0:
                continue

            # calculate errors for given bin
            de_attr_bin = design_error[(bins[j - 1] <= x_val[:, i]) & (x_val[:, i] < bin), :, i]
            de_avg, de_best = de_attr_bin[:, 0], de_attr_bin[:, 1]
            attr_bin_mean = bins[j - 1] + (bin - bins[j - 1]) / 2
            x_ids.append(attr_bin_mean)

            # check for empty lists
            if len(de_attr_bin) == 0:
                avg_mean.append(np.nan), best_mean.append(np.nan)
                avg_conf.append((np.nan, np.nan)), best_conf.append((np.nan, np.nan))
            else:
                avg_mean.append(np.mean(de_avg.flatten()))
                best_mean.append(np.mean(de_best.flatten()))
                avg_conf.append((np.quantile(de_avg, 0.25), np.quantile(de_avg, 0.75)))
                best_conf.append((np.quantile(de_best, 0.25), np.quantile(de_best, 0.75)))
        avg_conf = np.abs(np.asarray(avg_conf).transpose() - np.asarray(avg_mean))
        best_conf = np.abs(np.asarray(best_conf).transpose() - np.asarray(best_mean))

        # plot densities
        fig = add_densities(None, (x_train[:, i], x_val[:, i]), attr, ['train', 'val'], opacity=0.3, bottom=0.1, top=0.9)

        # plot losses
        offset = 0.005
        fig.add_trace(go.Scatter(x=(np.asarray(x_ids) - offset), y=avg_mean, name=f'design error ({n_gen})',
                                 line=dict(color=colors['de']['main']),
                                 error_y=dict(type='data', symmetric=False, array=avg_conf[0], arrayminus=avg_conf[1],
                                              color=colors['de']['main']),
                                 marker=dict(color=colors['de']['sec']),
                                 yaxis='y2'))
        fig.add_trace(go.Scatter(x=(np.asarray(x_ids) + offset), y=best_mean, name=f'design error ({n_best}/{n_gen})',
                                 line=dict(color=colors['de_s']['main']),
                                 error_y=dict(type='data', symmetric=False, array=best_conf[0],
                                              arrayminus=best_conf[1],
                                              color=colors['de_s']['main']),
                                 marker=dict(color=colors['de_s']['sec']),
                                 yaxis='y2'))

        fig.update_traces(line=dict(width=5),
                          marker=dict(size=15,
                                      line=dict(width=2,
                                                color='white')),
                          error_y=dict(thickness=3, width=3),
                          selector=dict(type='scatter'))

        # Set x and y axes title
        fig.update_xaxes(title_text=attr)
        fig.update_layout(yaxis=dict(anchor="x", showgrid=False, zeroline=False, visible=False),
                          yaxis2=dict(anchor="x", overlaying='y', title_text='design error', side='left', range=[0, yaxis]),
                          title={
                              'text': attr,
                              'xanchor': 'center',
                              'yanchor': 'top'}
                          )
        wandb.log({'Figure Model 04 - Design Errors/{}'.format(attr): fig})


# ++++++++++++++++++++++
# FIND W
# ++++++++++++++++++++++

def w_attr_range(w, x, requested, list_attrib, in_dim, weight=1, n_axis=5, train=True):
    # setup
    w = w.cpu().detach().numpy()

    # get range of requested attribute relative to how its distributed
    attr_id = list_attrib.index(requested)
    attr_ranges = np.linspace(0, 1, n_axis)

    f, axarr = plt.subplots(1, n_axis, figsize=(3 * n_axis, 3))
    # plt.suptitle("{} attribute range\n".format(requested))
    ids = np.empty(len(attr_ranges), dtype=int)
    for i, v in enumerate(attr_ranges):
        # find indices of best images given requirements
        index = find_w_indices_given_x(x, requested, [v], list_attrib, weight=weight)
        ids[i] = index
        im = axarr[i].imshow(w[index].reshape(in_dim))
        axarr[i].set_title("x = {}".format(round(x[index, attr_id].item(), 3)))
    # f.suptitle(f'{requested}')
    wandb.log({'Figure Data 02: Ranges/{}'.format(requested): plt})
    plt.close()


def rec_single(dataset, model, list_attrib, weight=1):
    w, x = dataset
    ids = []
    for key, rec_dict in rec_imgs.items():
        ids.append(find_w_indices_given_x(x, rec_dict['attr'], [rec_dict['value']], list_attrib, weight=weight).item())
    n_axis = len(rec_imgs)

    upper_row, bottom_row = [], []
    for n in range(n_axis):
        upper_row += [f'w{n}.1', f'x{n}']
        bottom_row += [f'w{n}.2', f'x{n}']
    gs_kw = dict(width_ratios=[5, 1] * n_axis, height_ratios=[1, 1])
    fig, ax_dict = plt.subplot_mosaic([upper_row, bottom_row],
                                      gridspec_kw=gs_kw, figsize=(4 * n_axis, 4),
                                      constrained_layout=True)

    w_in, x_in = w[ids], x[ids]
    w_out, x_hat = model.forward(w_in.unsqueeze(1), x_in)
    x_rec_hat = model.get_x_hat(w_out)
    w_err = (w_out - w_in).abs().mean(dim=(-2, -1))
    x_hat_err = (x_hat - x_in).abs().mean(dim=-1)
    x_rec_hat_err = (x_rec_hat - x_in).abs().mean(dim=-1)

    # detach all tensors
    w_in = w_in.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()
    w_out = w_out.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()
    w_err = w_err.cpu().detach().numpy()
    x_hat_err = x_hat_err.cpu().detach().numpy()
    x_rec_hat_err = x_rec_hat_err.cpu().detach().numpy()

    y_max = max(np.max(x_hat_err), np.max(x_rec_hat_err))
    dist = y_max * 0.1

    for i in range(n_axis):

        # plot w range
        ax_dict[f'w{i}.1'].imshow(w_in[i])
        ax_dict[f'w{i}.2'].imshow(w_out[i])
        ax_dict[f'w{i}.1'].set_title(f"panel #{i}")

        # plot x_rec and x_rec_hat errors
        ax_dict[f'x{i}'].bar(0.2, w_err[i], 0.4, label='error w_hat', color=colors['w_err']['sec'])
        ax_dict[f'x{i}'].bar(0.6, x_hat_err[i], 0.4, label='error x_hat', color=colors['x_err']['sec'])
        ax_dict[f'x{i}'].bar(0.8, x_rec_hat_err[i], 0.4, label='error x_rec_hat', color=colors['de']['main'],
                             yerr=np.abs(x_hat_err[i]), align='edge', capsize=5,
                             error_kw=dict(ecolor=colors['uncertainty'], elinewidth=2))

        # plt.xticks(x_spacing, x_axis)
        ax_dict[f'w{i}.1'].set_xticks([])
        ax_dict[f'w{i}.1'].set_yticks([])
        ax_dict[f'w{i}.2'].set_xticks([])
        ax_dict[f'w{i}.2'].set_yticks([])

        # remove frame
        ax_dict[f'x{i}'].spines['top'].set_visible(False)
        # ax_dict[f'x{i}'].spines['right'].set_visible(False)
        ax_dict[f'x{i}'].spines['bottom'].set_visible(False)
        ax_dict[f'x{i}'].spines['left'].set_visible(False)
        ax_dict[f'x{i}'].set_xticks([])

        # set x and y axis
        ax_dict[f'x{i}'].yaxis.tick_right()
        ax_dict[f'x{i}'].yaxis.set_label_position("right")
        ax_dict[f'x{i}'].set_ylim(ymin=0, ymax=y_max + dist)

    handles, labels = ax_dict[f'x{n_axis - 1}'].get_legend_handles_labels()
    ax_dict[f'x{i}'].legend(handles, labels, loc='center left', bbox_to_anchor=(1.3, 0.5))
    # plt.show()
    wandb.log({'Figure Model 05 - Selected Panels/Losses': fig})
    plt.close()


def combined_error(dataset, model, list_attrib, weight=1):
    w, x = dataset
    ids = []
    for key, rec_dict in rec_imgs.items():
        ids.append(find_w_indices_given_x(x, rec_dict['attr'], [rec_dict['value']], list_attrib, weight=weight).item())
    n_axis = len(rec_imgs)

    upper_row, bottom_row = [], []
    for n in range(n_axis):
        upper_row += [f'w{n}.1', f'x{n}']
        bottom_row += [f'w{n}.2', f'x{n}']
    gs_kw = dict(width_ratios=[1, 1] * n_axis, height_ratios=[1, 1])
    fig, ax_dict = plt.subplot_mosaic([upper_row, bottom_row],
                                      gridspec_kw=gs_kw, figsize=(4 * n_axis, 4),
                                      constrained_layout=True)

    w_in, x_in = w[ids], x[ids]
    w_out, x_hat = model.forward(w_in.unsqueeze(1), x_in)

    # detach all tensors
    x_in = x_in.cpu().detach().numpy()
    x_hat = x_hat.cpu().detach().numpy()
    w_in = w_in.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()
    w_out = w_out.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()

    ymax = max(np.max(np.abs(x_in)), np.max(x_hat))
    for i in range(n_axis):
        # plot w range
        ax_dict[f'w{i}.1'].imshow(w_in[i])
        ax_dict[f'w{i}.2'].imshow(w_out[i])
        ax_dict[f'w{i}.1'].set_title(f"panel #{i}")

        # plot x attribute error
        x_spacing = np.arange(model.num_attr)
        ax_dict[f'x{i}'].axhline(0, color='darkgray', lw=1)
        ax_dict[f'x{i}'].bar(x_spacing - 0.2, x_in[i], 0.4, label='x', color='beige')
        ax_dict[f'x{i}'].bar(x_spacing + 0.2, x_hat[i], 0.4, label='x_hat', color='mediumseagreen')
        ax_dict[f'x{i}'].bar(x_spacing + 0.1, x_in[i] - x_hat[i], 0.2, bottom=x_hat[i], label='x_hat error', color='orangered')

        # plt.xticks(x_spacing, x_axis)
        ax_dict[f'w{i}.1'].set_xticks([])
        ax_dict[f'w{i}.1'].set_yticks([])
        ax_dict[f'w{i}.2'].set_xticks([])
        ax_dict[f'w{i}.2'].set_yticks([])

        # remove frame
        ax_dict[f'x{i}'].spines['top'].set_visible(False)
        # ax_dict[f'x{i}'].spines['right'].set_visible(False)
        ax_dict[f'x{i}'].spines['bottom'].set_visible(False)
        ax_dict[f'x{i}'].spines['left'].set_visible(False)
        ax_dict[f'x{i}'].set_xticks([])

        # set x and y axis
        ax_dict[f'x{i}'].yaxis.tick_right()
        ax_dict[f'x{i}'].yaxis.set_label_position("right")
        ax_dict[f'x{i}'].set_ylim(ymin=0, ymax=ymax * 1.05)

    handles, labels = ax_dict[f'x{n_axis - 1}'].get_legend_handles_labels()
    ax_dict[f'x{i}'].legend(handles, labels, loc='center left', bbox_to_anchor=(1.3, 0.5))
    # plt.show()
    wandb.log({'Figure Model 05 - Selected Panels/Reconstruction': fig})
    plt.close()


def rec_w_attr_range(dataset, model, requested, list_attrib, weight=1, n_axis=5,
                     data_module = None, flag_unnorm = False):
    # setup
    w, x = dataset

    # get range of requested attribute relative to how its distributed
    attr_id = list_attrib.index(requested)
    # x_sort = x[x[:, attr_id].argsort()]
    # data_range = np.linspace(0, len(x) - 1, num=n_axis, endpoint=True).astype(int)
    # attr_ranges = [x_sort[d, attr_id] for d in data_range]
    attr_ranges = np.linspace(0, 1, n_axis)

    # get w_in and x_in tensor
    ids = []
    for i, v in enumerate(attr_ranges):
        # find indices of best images given requirements
        ids.append(find_w_indices_given_x(x, requested, [v], list_attrib, weight=weight).item())
    create_rec_range_plot(w, x, model, ids, attr_id, n_axis, 'Figure Model 02 - Reconstruct Ranges/{}'.format(requested),
                          data_module = data_module, flag_unnorm = flag_unnorm)


def create_rec_range_plot(w, x, model, ids, attr_id, n_axis, name, full_error=False,
                          data_module = None, flag_unnorm = False):
    upper_row, bottom_row = [], []
    for n in range(n_axis):
        upper_row += [f'w{n}.1', f'x{n}']
        bottom_row += [f'w{n}.2', f'x{n}']
    gs_kw = dict(width_ratios=[5, 1] * n_axis, height_ratios=[1, 1])
    fig, ax_dict = plt.subplot_mosaic([upper_row, bottom_row],
                                      gridspec_kw=gs_kw, figsize=(4 * n_axis, 4),
                                      constrained_layout=True)

    w_in, x_in = w[ids], x[ids]
    w_out, x_hat = model.forward(w_in.unsqueeze(1), x_in)
    x_rec_hat = model.get_x_hat(w_out)
    w_err = (w_out - w_in.reshape(w_out.size())).abs().mean(dim=(-2, -1))
    
    # detach all tensors
    w_in = w_in.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()
    w_out = w_out.reshape(-1, w.size()[-2], w.size()[-1]).cpu().detach().numpy()
    w_err = w_err.cpu().detach().numpy()
    x_in = x_in.cpu().detach().numpy()
    x_hat = x_hat.cpu().detach().numpy()
    x_rec_hat = x_rec_hat.cpu().detach().numpy()
    
    if (data_module is not None) and flag_unnorm:
        _, x_in = data_module.unnormalize(data_module.x_val[:3], x_in)
        _, x_hat = data_module.unnormalize(data_module.x_val[:3], x_hat)    
        _, x_rec_hat = data_module.unnormalize(data_module.x_val[:3], x_rec_hat)    

    x_rec_err = x_in[:, attr_id] - x_hat[:, attr_id]
    x_rec_hat_err = x_in[:, attr_id] - x_rec_hat[:, attr_id]

    y_min = min(np.min(x_in[:, attr_id]), np.min(x_hat[:, attr_id]), np.min(x_rec_hat[:, attr_id]))
    y_max = max(np.max(x_in[:, attr_id]), np.max(x_hat[:, attr_id]), np.max(x_rec_hat[:, attr_id]))
    dist = (y_max-y_min)*0.1

    for i in range(n_axis):
        # plot w range
        ax_dict[f'w{i}.1'].imshow(w_in[i])
        ax_dict[f'w{i}.2'].imshow(w_out[i])
        ax_dict[f'w{i}.1'].set_title(f"x = {round(float(x_in[i, attr_id]), 3)}")
        # ax_dict[f'w{i}.2'].set_title(f"w_rec error = {round(float(w_err[i]), 3)}")

        # plot x attribute
        ax_dict[f'x{i}'].axhline(0, color='darkgrey', lw=1)
        ax_dict[f'x{i}'].bar(0.2, x_in[i, attr_id], 0.4, label='x', color=colors['attr']['x'])

        # plot x_hat and x_rec_hat
        ax_dict[f'x{i}'].bar(0.6, x_hat[i, attr_id], 0.4, label='x_hat', color=colors['attr']['x_hat'])
        ax_dict[f'x{i}'].bar(0.8, x_rec_hat[i, attr_id], 0.4, label='x_rec_hat', color=colors['attr']['x_rec_hat'],
                             yerr=np.abs(x_rec_err[i]), align='edge', capsize=5,
                             error_kw=dict(ecolor=colors['uncertainty'], elinewidth=2))

        # plot x_rec and x_rec_hat errors
        ax_dict[f'x{i}'].bar(0.5, x_rec_err[i], 0.2, bottom=x_hat[i, attr_id], label='error x_hat',
                             color=colors['attr_err']['x_hat'])
        ax_dict[f'x{i}'].bar(0.9, x_rec_hat_err[i], 0.2, bottom=x_rec_hat[i, attr_id],
                             label='error x_rec_hat', color=colors['attr_err']['x_rec_hat'])

        # plt.xticks(x_spacing, x_axis)
        ax_dict[f'w{i}.1'].set_xticks([])
        ax_dict[f'w{i}.1'].set_yticks([])
        ax_dict[f'w{i}.2'].set_xticks([])
        ax_dict[f'w{i}.2'].set_yticks([])

        # remove frame
        ax_dict[f'x{i}'].spines['top'].set_visible(False)
        # ax_dict[f'x{i}'].spines['right'].set_visible(False)
        ax_dict[f'x{i}'].spines['bottom'].set_visible(False)
        ax_dict[f'x{i}'].spines['left'].set_visible(False)
        ax_dict[f'x{i}'].set_xticks([])

        # set x and y axis
        ax_dict[f'x{i}'].yaxis.tick_right()
        ax_dict[f'x{i}'].yaxis.set_label_position("right")
        ax_dict[f'x{i}'].set_ylim(ymin=y_min - dist, ymax=y_max + dist)

    handles, labels = ax_dict[f'x{n_axis-1}'].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right')
    # fig.suptitle(f'{requested}')
    wandb.log({name: fig})
    plt.close()


def w_grid_given_x(dataset, requested, list_attrib, in_dim, weight=1, n_axis=5):
    # ---------------------------
    # input
    # requested: list of two attributes
    # ---------------------------
    # output
    # w, x, indices: tensor, shape=(n_axis_x, n_axis_y, ...)
    # ---------------------------

    # setup
    assert len(requested) == 2, 'can not create grid with one attribute'
    w, x = dataset
    w = w.cpu().detach().numpy()

    # get ranges of requested attributes
    ranges = []
    min_max = []
    for attr in requested:
        attr_id = requested.index(attr)
        attr_min, attr_max = min(x[:, attr_id]).cpu().detach().numpy(), max(x[:, attr_id]).cpu().detach().numpy()
        min_max.append([attr_min, attr_max])
        ranges.append(np.linspace(attr_min, attr_max, num=n_axis))

    # compute combined range
    # x, y = np.meshgrid(ranges[0], ranges[1])
    # combined_range = np.array([x.flatten(), y.flatten()]).T

    w_grid = np.empty((n_axis * in_dim[0], n_axis * in_dim[1]))
    for i, v1 in enumerate(ranges[0]):
        for j, v2 in enumerate(ranges[1]):
            # find indices of best images given requirements
            index = find_w_indices_given_x(x, requested, [v1, v2], list_attrib, weight=weight)
            w_grid[(n_axis - 1 - i) * in_dim[0]:(n_axis - 1 - i + 1) * in_dim[0],
            j * in_dim[1]:(j + 1) * in_dim[1]] = w[index].reshape(in_dim)

    plt.figure(figsize=(10, 10))
    plt.imshow(w_grid, extent=[*min_max[0], *min_max[1]])
    plt.title('Continous w range of {}'.format(requested))
    plt.xlabel('{}'.format(requested[0]))
    plt.ylabel('{}'.format(requested[1]))

    wandb.log({'Figure Data 03: Grids/{}'.format(requested): plt})
    plt.close()


def find_w_indices_given_x(x, requested, values: list, all_attr, weight=1, n_imgs=1):
    # calculate "loss function" for each sample given the requested attributes
    attribute_diff = torch.empty((len(all_attr), len(x)))
    for i, attr in enumerate(all_attr):
        # if the attribute was requested, take the weighted difference to requested value
        if attr in requested:
            attr_id = requested.index(attr)
            attribute_diff[i] = (x[:, i] - values[attr_id]) * weight

        # if its a non-requested attribute, take the difference of its mean
        else:
            attribute_diff[i] = x[:, i] - x[:, i].mean()

    # sum up all differences and sort
    _, indices = attribute_diff.abs().sum(dim=0).sort()

    # get the indices of the n best images
    indices = indices[:n_imgs]

    # filter for the best w and x samples satisfying the attribute requests
    return indices


def plot_slices(slices, z):
    plt.rcParams["figure.figsize"] = [6, 6]
    plt.rcParams["figure.autolayout"] = True
    z += z.min().abs() + 0.1

    ax = plt.figure().add_subplot(projection='3d')
    # ax1.imshow(data, cmap="plasma", interpolation='nearest', origin='lower', extent=[0, 1, 0, 1])
    z = np.linspace(0.1, 0.9, len(slices))

    for i, slice in enumerate(slices):
        axis = np.linspace(0, 1, len(slice))
        data = np.array(slice)
        ax.contourf(axis, axis, data, len(slice)**2, zdir='z', offset=z[i].item(), cmap="Greys")
    plt.show()


def mesh3d(panels, dim, square=False):
    # how to call function
    from mayavi import mlab

    # 1d and 2d paddings to create solid mesh
    p1d_front = (1, 0)
    p1d_back = (0, 1)
    p2d = (1, 1, 1, 1)

    # get x and y coordinates
    xs = torch.linspace(1, 0, steps=dim)
    ys = torch.linspace(0, 1, steps=dim)
    xs = F.pad(F.pad(xs, p1d_back, "constant", 0), p1d_front, "constant", 1)
    ys = F.pad(F.pad(ys, p1d_front, "constant", 0), p1d_back, "constant", 1)
    x, y = torch.meshgrid(xs, ys, indexing='xy')

    # 2d panel
    # mlab.imshow(z)
    # plt.axis('off')
    # mlab.show()

    if square:
        n_axis_1 = math.ceil(math.sqrt(len(panels)))
        n_axis_2 = n_axis_1
        dist = 2.25
    else:
        n_axis_1 = len(panels)
        n_axis_2 = 1
        dist = 1.5
    # 3d panel
    for i in range(n_axis_1):
        for j in range(n_axis_2):
            k = i*n_axis_2 + j*1
            if k >= len(panels):
                break
            panel = panels[k].flatten(end_dim=-2)
            z = panel * 0.5 + 0.5
            z = z - z.min() + 0.02
            z = F.pad(z, p2d, "constant", 0)
            s = mlab.mesh(x-i*dist, y+j*dist, z, colormap='copper')
    plt.axis('off')
    mlab.show()
    mlab.close(all=True)



