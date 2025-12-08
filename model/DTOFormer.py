import torch
import torch.nn as nn
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.SelfAttention_Family import DSAttention, AttentionLayer, DSFourierAttention
from layers.Embed import DataEmbedding
import torch.nn.functional as F


class Projector(nn.Module):
   
    def __init__(self, enc_in, seq_len, hidden_dims, hidden_layers, output_dim, kernel_size=3):
        super(Projector, self).__init__()

        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.series_conv = nn.Conv1d(
            in_channels=enc_in,
            out_channels=enc_in,
            kernel_size=kernel_size,
            padding=padding,
            padding_mode='circular',
            groups=enc_in,
            bias=False
        )

        layers = [nn.Linear(2 * enc_in, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers-1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i+1]), nn.ReLU()]
        
        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def forward(self, x, stats):
        batch_size = x.shape[0]
        x = x.permute(0, 2, 1)                 # [B, E, S]
        x = self.series_conv(x)                # [B, E, S]
        x = x.mean(dim=2, keepdim=True)        # [B, E, 1]
        x = x.permute(0, 2, 1)                 # [B, 1, E]
        x = torch.cat([x, stats], dim=1)       # [B, 2, E]
        x = x.reshape(batch_size, -1)          # [B, 2E]
        y = self.backbone(x)                   # [B, O]

        return y
class AvgPoolDecomposer(nn.Module):
    """Decompose series into trend-cyclical and seasonal residual via moving-average."""
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel = kernel_size
    def forward(self, x):
        pad_total = self.kernel - 1
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
 
        x_perm = x.permute(0,2,1)  # [B, F, L]
        x_pad = F.pad(x_perm, (pad_left, pad_right), mode='reflect')  # [B, F, L+kernel-1]
        x_t = F.avg_pool1d(x_pad, kernel_size=self.kernel, stride=1)  # [B, F, L]
        x_t = x_t.permute(0,2,1)  # [B, L, F]
        x_s = x - x_t
        return x_t, x_s  # trend, seasonal

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.output_attention = configs.output_attention

      
        self.enc_embedding = DataEmbedding(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                           configs.dropout)
        self.dec_embedding = DataEmbedding(configs.dec_in, configs.d_model, configs.embed, configs.freq,
                                           configs.dropout)
       
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        DSFourierAttention(mask_flag=False, factor=configs.factor,
                                    attention_dropout=configs.dropout,
                                    output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        DSFourierAttention(mask_flag=True, factor=configs.factor,
                                    attention_dropout=configs.dropout,
                                    output_attention=False),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        DSFourierAttention(mask_flag=False, factor=configs.factor,
                                    attention_dropout=configs.dropout,
                                    output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for l in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
        )

        self.tau_learner   = Projector(enc_in=configs.enc_in, seq_len=configs.seq_len, hidden_dims=configs.p_hidden_dims, hidden_layers=configs.p_hidden_layers, output_dim=1)
        self.delta_learner = Projector(enc_in=configs.enc_in, seq_len=configs.seq_len, hidden_dims=configs.p_hidden_dims, hidden_layers=configs.p_hidden_layers, output_dim=configs.seq_len)

        self.decomposer = AvgPoolDecomposer(configs.ts_moving_avg)

        self.trend_linear = nn.Linear(self.seq_len, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):

        X_t_raw, X_S_raw = self.decomposer(x_enc)

        mean_t = X_t_raw.mean(1, keepdim=True).detach()
        std_t = torch.sqrt(torch.var(X_t_raw, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        X_t = (X_t_raw - mean_t) / std_t
        mean_S = X_S_raw.mean(1, keepdim=True).detach()
        std_S = torch.sqrt(torch.var(X_S_raw, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        X_Sn = (X_S_raw - mean_S) / std_S

        B, L, F = X_t.shape
        X_flat = X_t.permute(0,2,1).reshape(-1, self.seq_len)    # [B*F, L]
        Y_Tn = self.trend_linear(X_flat)                         # [B*F, pred_len]
        Y_T = Y_Tn.view(B, F, self.pred_len).permute(0,2,1)      # [B, pred_len, F]
        tau_S_raw = self.tau_learner(X_S_raw, std_S)
        tau_S = tau_S_raw.clamp(-5, 5).exp()
        delta_S_raw = self.delta_learner(X_S_raw, mean_S)
        delta_S = delta_S_raw.clamp(-10, 10)
        B, L, F = X_Sn.shape
        zeros = X_Sn.new_zeros((B, self.pred_len, F))
        dec_in_S = torch.cat([X_Sn[:, -self.label_len:, :], zeros], dim=1)
        enc_S = self.enc_embedding(X_Sn, x_mark_enc)
        enc_S, attns = self.encoder(enc_S, attn_mask=enc_self_mask, tau=tau_S, delta=delta_S)
        dec_S = self.dec_embedding(dec_in_S, x_mark_dec)
        dec_S = self.decoder(dec_S, enc_S,
                             x_mask=dec_self_mask, cross_mask=dec_enc_mask,
                             tau=tau_S, delta=delta_S)
        Y_Sn = dec_S[:, -self.pred_len:, :]
        Y_S = Y_Sn * std_S + mean_S

        Y_T = Y_T * std_t + mean_t

        Y = Y_S + Y_T
        if self.output_attention:
            return Y, Y_S, Y_T, attns
        else:
            return Y, Y_S, Y_T
