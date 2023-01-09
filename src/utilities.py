import math
import torch
import numpy as np
import matplotlib as plt


# Different function for transforming and showing the spectral domain
def draw_circle(shape, d_fraction):
    '''
    Input:
    shape    : tuple (height, width)
    diameter : scalar
    
    Output:
    np.array of shape  that says True within a circle with diameter =  around center
    '''
    assert len(shape) == 2
    TF = np.zeros(shape, dtype=np.bool)
    center = np.array(TF.shape) / 2.0
    diameter = d_fraction * shape[0]

    for iy in range(shape[0]):
        for ix in range(shape[1]):
            TF[iy, ix] = (iy - center[0]) ** 2 + (ix - center[1]) ** 2 < diameter ** 2
    return TF


def imshow_fft(fft):
    magnitude_spectrum = 20 * np.log(np.abs(fft))
    return plt.imshow(magnitude_spectrum, cmap="gray")


def filter_circle(TFcircleIN, fft_img_channel):
    temp = np.zeros(fft_img_channel.shape, dtype=complex)
    if np.ndim(temp) > 2:
        temp[:, TFcircleIN] = fft_img_channel[:, TFcircleIN]
    else:
        temp[TFcircleIN] = fft_img_channel[TFcircleIN]
    return temp


def filter_circle_torch(TFcircleIN, fft_img_channel):
    temp = torch.zeros_like(fft_img_channel, dtype=torch.complex64)
    temp[:, :, TFcircleIN] = fft_img_channel[:, :, TFcircleIN]
    return temp


def inv_FFT_all_channel_torch(fft_img):
    return torch.fft.ifft2(torch.fft.ifftshift(fft_img))


def filters_torch(dim_patch, vec_rad):
    filt_aux = np.zeros(dim_patch).astype(bool)
    all_filt = []
    for r in vec_rad:
        all_filt.append(~filt_aux * draw_circle(dim_patch, r))
        filt_aux = draw_circle(dim_patch, r)
    all_filt.append(torch.tensor(~filt_aux, dtype=torch.bool))
    return all_filt


def all_transf_fft(filt, fft_img):
    return inv_FFT_all_channel_torch(filter_circle_torch(filt, fft_img))


def to_tuple(num):
    return num if isinstance(num, tuple) else (num, num)


def conv_output_shape(h_w, k=1, s=1, p=1, d=1):
    h_w, k, s, p, d = to_tuple(h_w), to_tuple(k), to_tuple(s), to_tuple(p), to_tuple(d)

    h = (h_w[0] + (2 * p[0]) - (d[0] * (k[0] - 1)) - 1) // s[0] + 1
    w = (h_w[1] + (2 * p[1]) - (d[1] * (k[1] - 1)) - 1) // s[1] + 1
    return h, w


def get_cnn_dims21(last_dim, max_pool, k=1, s=1, p=0, d=1):
    # get cnn block dimension
    conv_dim = conv_output_shape(last_dim, k=k, s=s, p=p, d=d)

    if max_pool > 1:
        out_dim = conv_output_shape(conv_dim, k=max_pool, s=max_pool, p=0, d=d)
        dec_stride = s * max_pool
    else:
        out_dim = conv_dim
        dec_stride = s
    dec_pad = convtransp2d_get_padding(out_dim, last_dim, k=k, s=dec_stride, d=d)
    return out_dim, dec_pad


def get_cnn_dims22(last_dim, max_pool, k=1, s=1, p=0, d=1):
    # get cnn block dimension
    conv_dim = conv_output_shape(last_dim, k=k, s=s, p=p, d=d)
    out_dim = conv_output_shape(conv_dim, k=max_pool, s=max_pool, p=0, d=d)

    pad1, out_pad1 = convtransp2d_get_padding(out_dim, conv_dim, k=max_pool, s=max_pool, d=d)
    pad2, out_pad2 = convtransp2d_get_padding(conv_dim, last_dim, k=k, s=s, d=d)

    # pack pad1 and pad2
    dec_paddings = ((pad1, pad2), (out_pad1, out_pad2))
    return out_dim, dec_paddings


def get_cnn_dims32(last_dim, max_pool, k=1, s=1, p=0, d=1):
    # get cnn block dimension
    conv1_dim = conv_output_shape(last_dim, k=k, s=s, p=p, d=d)
    conv2_dim = conv_output_shape(conv1_dim, k=k, s=s, p=p, d=d)

    if max_pool > 1:
        out_dim = conv_output_shape(conv2_dim, k=max_pool, s=max_pool, p=0, d=d)
        dec_stride = s * max_pool
    else:
        out_dim = conv2_dim
        dec_stride = s

    # backwards iterate with convtransp - first out_dim to conv1_dim, then conv1_dim to initial dim
    pad1, out_pad1 = convtransp2d_get_padding(out_dim, conv1_dim, k=k, s=dec_stride, d=d)
    pad2, out_pad2 = convtransp2d_get_padding(conv1_dim, last_dim, k=k, s=s, d=d)

    # pack pad1 and pad2
    dec_paddings = ((pad1, pad2), (out_pad1, out_pad2))
    return out_dim, dec_paddings


def convtransp2d_get_padding(h_w_in, h_w_out, k=1, s=1, d=1):
    h_w_in, h_w_out, k, s, d = to_tuple(h_w_in), to_tuple(h_w_out), to_tuple(k), to_tuple(s), to_tuple(d)

    p_h = -(h_w_out[0] - 1 - d[0] * (k[0] - 1) - (h_w_in[0] - 1) * s[0]) / 2
    p_w = -(h_w_out[1] - 1 - d[1] * (k[1] - 1) - (h_w_in[1] - 1) * s[1]) / 2

    if p_h > math.floor(p_h) and p_w > math.floor(p_w):
        p = (math.ceil(p_h), math.ceil(p_w))
        out_p = (1, 1)
    else:
        p = (math.floor(p_h), math.floor(p_w))
        out_p = (0, 0)
    assert p[0] >= 0 and p[1] >= 0 and out_p[0] >= 0 and out_p[1] >= 0, 'negative pads'
    return p, out_p

