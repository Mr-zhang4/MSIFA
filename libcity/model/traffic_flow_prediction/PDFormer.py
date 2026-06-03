import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from functools import partial
from logging import getLogger
from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


def drop_path(x, drop_prob=0., training=False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class TokenEmbedding(nn.Module):
    def __init__(self, input_dim, embed_dim, norm_layer=None):
        super().__init__()
        self.token_embed = nn.Linear(input_dim, embed_dim, bias=True)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x):
        x = self.token_embed(x)
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_dim).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)].unsqueeze(2).expand_as(x).detach()


class LaplacianPE(nn.Module):
    def __init__(self, lape_dim, embed_dim):
        super().__init__()
        self.embedding_lap_pos_enc = nn.Linear(lape_dim, embed_dim)

    def forward(self, lap_mx):
        lap_pos_enc = self.embedding_lap_pos_enc(lap_mx).unsqueeze(0).unsqueeze(0)
        return lap_pos_enc


class DataEmbedding(nn.Module):
    def __init__(
        self, feature_dim, embed_dim, lape_dim, adj_mx, drop=0.,
        add_time_in_day=False, add_day_in_week=False, device=torch.device('cpu'),
        use_context_gate=False, context_dim=0, context_hidden_dim=32,
    ):
        super().__init__()

        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week

        self.device = device
        self.embed_dim = embed_dim
        self.feature_dim = feature_dim

        self.use_context_gate = use_context_gate
        self.context_dim = context_dim
        self.context_hidden_dim = context_hidden_dim

        self.value_embedding = TokenEmbedding(feature_dim, embed_dim)

        self.position_encoding = PositionalEncoding(embed_dim)
        if self.add_time_in_day:
            self.minute_size = 1440
            self.daytime_embedding = nn.Embedding(self.minute_size, embed_dim)
        if self.add_day_in_week:
            weekday_size = 7
            self.weekday_embedding = nn.Embedding(weekday_size, embed_dim)
        self.spatial_embedding = LaplacianPE(lape_dim, embed_dim)

        if self.use_context_gate and self.context_dim > 0:
            # Context Residual Adapter with LayerNorm
            # Normalize multi-source context before MLP to reduce scale disturbance.
            self.context_norm = nn.LayerNorm(self.context_dim)

            self.context_mlp = nn.Sequential(
                nn.Linear(self.context_dim, self.context_hidden_dim),
                nn.GELU(),
                nn.Linear(self.context_hidden_dim, embed_dim)
            )

            # Smaller initial residual strength to avoid disturbing short-term prediction.
            self.context_alpha = nn.Parameter(torch.tensor(0.03))

        self.dropout = nn.Dropout(drop)

    def forward(self, x, lap_mx):
        origin_x = x
        expected_min_dim = self.feature_dim
        if self.add_time_in_day:
            expected_min_dim += 1
        if self.add_day_in_week:
            expected_min_dim += 7
        if self.use_context_gate and self.context_dim > 0:
            expected_min_dim += self.context_dim

        assert origin_x.size(-1) >= expected_min_dim, \
            f"Input last dim {origin_x.size(-1)} < expected {expected_min_dim}"
        x = self.value_embedding(origin_x[:, :, :, :self.feature_dim])
        x += self.position_encoding(x)

        if self.add_time_in_day:
            tod_idx = (origin_x[:, :, :, self.feature_dim] * self.minute_size).round().long()
            tod_idx = torch.clamp(tod_idx, 0, self.minute_size - 1)
            x += self.daytime_embedding(tod_idx)

        if self.add_day_in_week:
            dow_onehot = origin_x[:, :, :, self.feature_dim + 1: self.feature_dim + 8]
            dow_idx = dow_onehot.argmax(dim=3)
            dow_idx = torch.clamp(dow_idx, 0, 6)
            x += self.weekday_embedding(dow_idx)

        x += self.spatial_embedding(lap_mx)

        if self.use_context_gate and self.context_dim > 0:
            ctx_start = self.feature_dim
            if self.add_time_in_day:
                ctx_start += 1
            if self.add_day_in_week:
                ctx_start += 7

            context = origin_x[:, :, :, ctx_start:ctx_start + self.context_dim]
            context = context.mean(dim=2, keepdim=True)

            # Normalize context before residual injection.
            context = self.context_norm(context)
            context_emb = self.context_mlp(context)

            # Global context residual adapter.
            x = x + self.context_alpha * context_emb.expand(-1, -1, x.size(2), -1)

        x = self.dropout(x)
        return x

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Chomp2d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp2d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :x.shape[2] - self.chomp_size, :].contiguous()


class STSelfAttention(nn.Module):
    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2, qkv_bias=False,
        attn_drop=0., proj_drop=0., device=torch.device('cpu'), output_dim=1,
    ):
        super().__init__()
        assert dim % (geo_num_heads + sem_num_heads + t_num_heads) == 0
        self.geo_num_heads = geo_num_heads
        self.sem_num_heads = sem_num_heads
        self.t_num_heads = t_num_heads
        self.head_dim = dim // (geo_num_heads + sem_num_heads + t_num_heads)
        self.scale = self.head_dim ** -0.5
        self.device = device
        self.s_attn_size = s_attn_size
        self.t_attn_size = t_attn_size
        self.geo_ratio = geo_num_heads / (geo_num_heads + sem_num_heads + t_num_heads)
        self.sem_ratio = sem_num_heads / (geo_num_heads + sem_num_heads + t_num_heads)
        self.t_ratio = 1 - self.geo_ratio - self.sem_ratio
        self.output_dim = output_dim

        self.pattern_q_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])
        self.pattern_k_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])
        self.pattern_v_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])

        self.geo_q_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_k_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_v_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_attn_drop = nn.Dropout(attn_drop)

        self.sem_q_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_k_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_v_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_attn_drop = nn.Dropout(attn_drop)

        self.t_q_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_k_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_v_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        B, T, N, D = x.shape
        t_q = self.t_q_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_k = self.t_k_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_v = self.t_v_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_q = t_q.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_k = t_k.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_v = t_v.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_attn = (t_q @ t_k.transpose(-2, -1)) * self.scale
        t_attn = t_attn.softmax(dim=-1)
        t_attn = self.t_attn_drop(t_attn)
        t_x = (t_attn @ t_v).transpose(2, 3).reshape(B, N, T, int(D * self.t_ratio)).transpose(1, 2)

        geo_q = self.geo_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        geo_k = self.geo_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        for i in range(self.output_dim):
            pattern_q = self.pattern_q_linears[i](x_patterns[..., i])
            pattern_k = self.pattern_k_linears[i](pattern_keys[..., i])
            pattern_v = self.pattern_v_linears[i](pattern_keys[..., i])
            pattern_attn = (pattern_q @ pattern_k.transpose(-2, -1)) * self.scale
            pattern_attn = pattern_attn.softmax(dim=-1)
            geo_k += pattern_attn @ pattern_v
        geo_v = self.geo_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        geo_q = geo_q.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        geo_k = geo_k.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        geo_v = geo_v.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        geo_attn = (geo_q @ geo_k.transpose(-2, -1)) * self.scale
        if geo_mask is not None:
            geo_attn.masked_fill_(geo_mask, float('-inf'))
        geo_attn = geo_attn.softmax(dim=-1)
        geo_attn = self.geo_attn_drop(geo_attn)
        geo_x = (geo_attn @ geo_v).transpose(2, 3).reshape(B, T, N, int(D * self.geo_ratio))

        sem_q = self.sem_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_k = self.sem_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_v = self.sem_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_q = sem_q.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_k = sem_k.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_v = sem_v.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_attn = (sem_q @ sem_k.transpose(-2, -1)) * self.scale
        if sem_mask is not None:
            sem_attn.masked_fill_(sem_mask, float('-inf'))
        sem_attn = sem_attn.softmax(dim=-1)
        sem_attn = self.sem_attn_drop(sem_attn)
        sem_x = (sem_attn @ sem_v).transpose(2, 3).reshape(B, T, N, int(D * self.sem_ratio))

        x = self.proj(torch.cat([t_x, geo_x, sem_x], dim=-1))
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TemporalSelfAttention(nn.Module):
    def __init__(
        self, dim, dim_out, t_attn_size, t_num_heads=6, qkv_bias=False,
        attn_drop=0., proj_drop=0., device=torch.device('cpu'),
    ):
        super().__init__()
        assert dim % t_num_heads == 0
        self.t_num_heads = t_num_heads
        self.head_dim = dim // t_num_heads
        self.scale = self.head_dim ** -0.5
        self.device = device
        self.t_attn_size = t_attn_size

        self.t_q_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_k_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_v_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim_out)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, T, N, D = x.shape
        t_q = self.t_q_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_k = self.t_k_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_v = self.t_v_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_q = t_q.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_k = t_k.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_v = t_v.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        t_attn = (t_q @ t_k.transpose(-2, -1)) * self.scale

        t_attn = t_attn.softmax(dim=-1)
        t_attn = self.t_attn_drop(t_attn)

        t_x = (t_attn @ t_v).transpose(2, 3).reshape(B, N, T, D).transpose(1, 2)

        x = self.proj(t_x)
        x = self.proj_drop(x)
        return x


class STEncoderBlock(nn.Module):

    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
        drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, device=torch.device('cpu'), type_ln="pre", output_dim=1,
    ):
        super().__init__()
        self.type_ln = type_ln
        self.norm1 = norm_layer(dim)
        self.st_attn = STSelfAttention(
            dim, s_attn_size, t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads, t_num_heads=t_num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop, device=device, output_dim=output_dim,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        if self.type_ln == 'pre':
            x = x + self.drop_path(self.st_attn(self.norm1(x), x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        elif self.type_ln == 'post':
            x = self.norm1(x + self.drop_path(self.st_attn(x, x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask)))
            x = self.norm2(x + self.drop_path(self.mlp(x)))
        return x


class PDFormer(AbstractTrafficStateModel):
    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)

        self._scaler = self.data_feature.get('scaler')
        self.num_nodes = self.data_feature.get("num_nodes", 1)
        self.feature_dim = self.data_feature.get("feature_dim", 1)
        self.ext_dim = self.data_feature.get("ext_dim", 0)
        self.num_batches = self.data_feature.get('num_batches', 1)
        self.dtw_matrix = self.data_feature.get('dtw_matrix')
        self.adj_mx = data_feature.get('adj_mx')
        sd_mx = data_feature.get('sd_mx')
        sh_mx = data_feature.get('sh_mx')
        self._logger = getLogger()
        self.dataset = config.get('dataset')

        self.embed_dim = config.get('embed_dim', 64)
        self.skip_dim = config.get("skip_dim", 256)
        lape_dim = config.get('lape_dim', 8)
        geo_num_heads = config.get('geo_num_heads', 4)
        sem_num_heads = config.get('sem_num_heads', 2)
        t_num_heads = config.get('t_num_heads', 2)
        mlp_ratio = config.get("mlp_ratio", 4)
        qkv_bias = config.get("qkv_bias", True)
        drop = config.get("drop", 0.)
        attn_drop = config.get("attn_drop", 0.)
        drop_path = config.get("drop_path", 0.3)
        self.s_attn_size = config.get("s_attn_size", 3)
        self.t_attn_size = config.get("t_attn_size", 3)
        enc_depth = config.get("enc_depth", 6)
        type_ln = config.get("type_ln", "pre")
        self.type_short_path = config.get("type_short_path", "hop")

        self.output_dim = config.get('output_dim', 1)
        self.input_window = config.get("input_window", 12)
        self.output_window = config.get('output_window', 12)
        add_time_in_day = config.get("add_time_in_day", True)
        add_day_in_week = config.get("add_day_in_week", True)
        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week
        self.device = config.get('device', torch.device('cpu'))
        self.world_size = config.get('world_size', 1)
        self.huber_delta = config.get('huber_delta', 1)
        self.quan_delta = config.get('quan_delta', 0.25)
        self.far_mask_delta = config.get('far_mask_delta', 5)
        self.dtw_delta = config.get('dtw_delta', 5)

        self.use_curriculum_learning = config.get('use_curriculum_learning', True)
        self.step_size = config.get('step_size', 2500)
        self.max_epoch = config.get('max_epoch', 200)
        self.task_level = config.get('task_level', 0)
        if self.max_epoch * self.num_batches * self.world_size < self.step_size * self.output_window:
            self._logger.warning('Parameter `step_size` is too big with {} epochs and '
                                 'the model cannot be trained for all time steps.'.format(self.max_epoch))
        if self.use_curriculum_learning:
            self._logger.info('Use use_curriculum_learning!')

        if self.type_short_path == "dist":
            distances = sd_mx[~np.isinf(sd_mx)].flatten()
            std = distances.std()
            sd_mx = np.exp(-np.square(sd_mx / std))
            self.far_mask = torch.zeros(self.num_nodes, self.num_nodes).to(self.device)
            self.far_mask[sd_mx < self.far_mask_delta] = 1
            self.far_mask = self.far_mask.bool()
        else:
            sh_mx = sh_mx.T
            self.geo_mask = torch.zeros(self.num_nodes, self.num_nodes).to(self.device)
            self.geo_mask[sh_mx >= self.far_mask_delta] = 1
            self.geo_mask = self.geo_mask.bool()
            self.sem_mask = torch.ones(self.num_nodes, self.num_nodes).to(self.device)
            sem_mask = self.dtw_matrix.argsort(axis=1)[:, :self.dtw_delta]
            for i in range(self.sem_mask.shape[0]):
                self.sem_mask[i][sem_mask[i]] = 0
            self.sem_mask = self.sem_mask.bool()

        self.pattern_keys = torch.from_numpy(data_feature.get('pattern_keys')).float().to(self.device)
        self.pattern_embeddings = nn.ModuleList([
            TokenEmbedding(self.s_attn_size, self.embed_dim) for _ in range(self.output_dim)
        ])

        self.use_context_gate = config.get('use_context_gate', False)
        self.context_dim = config.get('context_dim', 0)
        self.context_hidden_dim = config.get('context_hidden_dim', 32)

        # Context fusion type:
        #   "early": inject context into embedding, previous residual-adapter version
        #   "late" : keep PDFormer backbone unchanged and add context only to final prediction
        self.context_fusion_type = config.get('context_fusion_type', 'early')
        self.use_early_context = self.use_context_gate and self.context_fusion_type == 'early'
        self.use_late_context = self.use_context_gate and self.context_fusion_type == 'late'

        # Multi-Graph Structural Prior Adapter.
        # Innovation 2: explicitly inject road topology, dynamic DTW similarity,
        # and self-conservative prior without changing PDFormer's attention blocks.
        self.use_structural_prior = config.get('use_structural_prior', False)
        self.structural_hops = int(config.get('structural_hops', 1))
        self.structural_alpha_init = float(config.get('structural_alpha', 0.05))
        self.structural_dtw_topk = int(config.get('structural_dtw_topk', 20))
        self.structural_use_dtw = config.get('structural_use_dtw', True)
        self.structural_use_topo = config.get('structural_use_topo', True)
        self.structural_use_self = config.get('structural_use_self', True)

        self.enc_embed_layer = DataEmbedding(
            self.feature_dim - self.ext_dim, self.embed_dim, lape_dim, self.adj_mx, drop=drop,
            add_time_in_day=add_time_in_day, add_day_in_week=add_day_in_week, device=self.device,
            use_context_gate=self.use_early_context, context_dim=self.context_dim,
            context_hidden_dim=self.context_hidden_dim,
        )

        if self.use_structural_prior:
            struct_adj_stack, struct_graph_names = self._build_multi_graph_structural_adj(
                self.adj_mx, self.dtw_matrix
            )
            self.register_buffer('struct_adj_stack', struct_adj_stack)
            self.struct_graph_names = struct_graph_names

            # Learnable fusion weights for multiple structural priors.
            # softmax(struct_graph_logits) gives weights for A_topo, A_dtw, and A_self.
            self.struct_graph_logits = nn.Parameter(
                torch.zeros(len(struct_graph_names), dtype=torch.float32)
            )

            self.structural_norm = nn.LayerNorm(self.embed_dim)
            self.structural_proj = nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
            )
            self.structural_alpha = nn.Parameter(
                torch.tensor(self.structural_alpha_init, dtype=torch.float32)
            )

        enc_dpr = [x.item() for x in torch.linspace(0, drop_path, enc_depth)]
        self.encoder_blocks = nn.ModuleList([
            STEncoderBlock(
                dim=self.embed_dim, s_attn_size=self.s_attn_size, t_attn_size=self.t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads, t_num_heads=t_num_heads,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop, drop_path=enc_dpr[i], act_layer=nn.GELU,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), device=self.device, type_ln=type_ln, output_dim=self.output_dim,
            ) for i in range(enc_depth)
        ])

        self.skip_convs = nn.ModuleList([
            nn.Conv2d(
                in_channels=self.embed_dim, out_channels=self.skip_dim, kernel_size=1,
            ) for _ in range(enc_depth)
        ])

        self.end_conv1 = nn.Conv2d(
            in_channels=self.input_window, out_channels=self.output_window, kernel_size=1, bias=True,
        )
        self.end_conv2 = nn.Conv2d(
            in_channels=self.skip_dim, out_channels=self.output_dim, kernel_size=1, bias=True,
        )

        # Late Context Adapter:
        # It does not modify the embedding or encoder states.
        # It only produces a small horizon-wise residual correction for the final prediction.
        if self.use_late_context and self.context_dim > 0:
            self.late_context_norm = nn.LayerNorm(self.context_dim)
            self.late_context_encoder = nn.Sequential(
                nn.Linear(self.input_window * self.context_dim, self.context_hidden_dim),
                nn.GELU(),
                nn.Linear(self.context_hidden_dim, self.context_hidden_dim),
                nn.GELU(),
            )
            self.late_context_proj = nn.Linear(
                self.context_hidden_dim, self.output_window * self.output_dim
            )

            # Small horizon-aware residual strength.
            # Early horizons are weakly corrected; later horizons receive stronger context correction.
            # These two values can be controlled in JSON config:
            #   "late_context_alpha_start": 0.005,
            #   "late_context_alpha_end": 0.05
            late_context_alpha_start = config.get('late_context_alpha_start', 0.005)
            late_context_alpha_end = config.get('late_context_alpha_end', 0.05)

            horizon_alpha = torch.linspace(
                late_context_alpha_start,
                late_context_alpha_end,
                self.output_window
            ).view(1, self.output_window, 1, 1)

            self.late_context_alpha = nn.Parameter(horizon_alpha)

            # Near-zero initialization keeps the model close to baseline at the beginning.
            nn.init.normal_(self.late_context_proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.late_context_proj.bias)

    def _row_normalize_np(self, mat):
        """Row-normalize a numpy matrix safely."""
        row_sum = mat.sum(axis=1, keepdims=True)
        row_sum[row_sum < 1e-6] = 1.0
        return mat / row_sum

    def _build_topology_adj(self, adj_mx):
        """Build topology/distance-based structural prior from MadridCTX.rel.

        The raw adj_mx may contain inf for disconnected node pairs.
        Finite positive values are converted to similarity by Gaussian/RBF decay.
        """
        adj = np.array(adj_mx, dtype=np.float32)
        finite_mask = np.isfinite(adj) & (adj > 0)

        topo = np.zeros_like(adj, dtype=np.float32)

        if finite_mask.any():
            vals = adj[finite_mask]
            scale = np.std(vals)
            if not np.isfinite(scale) or scale < 1e-6:
                scale = np.mean(vals)
            if not np.isfinite(scale) or scale < 1e-6:
                scale = 1.0

            topo[finite_mask] = np.exp(-adj[finite_mask] / scale)

        # Keep self-loop for numerical stability.
        np.fill_diagonal(topo, 1.0)
        topo = self._row_normalize_np(topo)

        return topo

    def _build_dtw_adj(self, dtw_matrix):
        """Build dynamic-similarity structural prior from DTW matrix.

        Smaller DTW distance means more similar historical traffic pattern.
        We keep top-k most similar nodes for each node to avoid a fully dense graph.
        """
        if dtw_matrix is None:
            return None

        dtw = np.array(dtw_matrix, dtype=np.float32)
        if dtw.ndim != 2 or dtw.shape[0] != dtw.shape[1]:
            return None

        n = dtw.shape[0]
        dtw = np.where(np.isfinite(dtw), dtw, np.inf)

        # Exclude self when constructing DTW graph; self graph is handled separately.
        np.fill_diagonal(dtw, np.inf)

        dtw_adj = np.zeros((n, n), dtype=np.float32)
        topk = max(1, min(int(self.structural_dtw_topk), n - 1))

        finite_vals = dtw[np.isfinite(dtw)]
        if finite_vals.size == 0:
            return None

        sigma = np.std(finite_vals)
        if not np.isfinite(sigma) or sigma < 1e-6:
            sigma = np.mean(finite_vals)
        if not np.isfinite(sigma) or sigma < 1e-6:
            sigma = 1.0

        for i in range(n):
            row = dtw[i]
            valid_idx = np.where(np.isfinite(row))[0]

            if valid_idx.size == 0:
                continue

            # Select top-k nearest/similar nodes.
            k = min(topk, valid_idx.size)
            selected = valid_idx[np.argsort(row[valid_idx])[:k]]
            dtw_adj[i, selected] = np.exp(-row[selected] / sigma)

        dtw_adj = self._row_normalize_np(dtw_adj)
        return dtw_adj

    def _build_self_adj(self):
        """Build identity/self-conservative structural prior."""
        return np.eye(self.num_nodes, dtype=np.float32)

    def _build_multi_graph_structural_adj(self, adj_mx, dtw_matrix):
        """Build stacked structural-prior graphs.

        Graphs:
            A_topo: road topology/distance graph from .rel
            A_dtw : dynamic similarity graph from DTW matrix
            A_self: identity graph to prevent over-smoothing

        Return:
            struct_adj_stack: Tensor [G, N, N]
            graph_names: list[str]
        """
        graph_list = []
        graph_names = []

        if self.structural_use_topo:
            topo = self._build_topology_adj(adj_mx)
            graph_list.append(topo)
            graph_names.append('topo')

        if self.structural_use_dtw:
            dtw_adj = self._build_dtw_adj(dtw_matrix)
            if dtw_adj is not None:
                graph_list.append(dtw_adj)
                graph_names.append('dtw')

        if self.structural_use_self:
            graph_list.append(self._build_self_adj())
            graph_names.append('self')

        if len(graph_list) == 0:
            graph_list.append(self._build_self_adj())
            graph_names.append('self')

        stack = np.stack(graph_list, axis=0).astype(np.float32)

        self._logger.info(
            'Use Multi-Graph Structural Prior Adapter with graphs: {}'.format(graph_names)
        )

        return torch.tensor(stack, dtype=torch.float32, device=self.device), graph_names

    def _apply_structural_prior(self, enc):
        """Apply multi-graph structural residual adapter.

        enc shape: [B, T, N, D]

        The adapter learns softmax weights over multiple structural graphs,
        performs graph diffusion over nodes, and injects the result as a small residual:
            H' = H + beta * MLP( A_fused H )
        """
        if not self.use_structural_prior:
            return enc

        graph_weights = torch.softmax(self.struct_graph_logits, dim=0)
        fused_adj = torch.sum(
            graph_weights.view(-1, 1, 1) * self.struct_adj_stack,
            dim=0
        )  # [N, N]

        z = enc
        hops = max(1, int(self.structural_hops))

        for _ in range(hops):
            z = torch.einsum('ij,btjd->btid', fused_adj, z)

        z = self.structural_norm(z)
        z = self.structural_proj(z)

        return enc + self.structural_alpha * z

    def _extract_global_context(self, x):
        """Extract global external context from raw input x.

        x shape: [B, input_window, N, C_total]
        With current MadridCTX:
            traffic feature: 1
            time_in_day: 1
            day_in_week: 7
            external context starts at channel 9
        """
        base_feature_dim = self.feature_dim - self.ext_dim

        ctx_start = base_feature_dim
        if self.add_time_in_day:
            ctx_start += 1
        if self.add_day_in_week:
            ctx_start += 7

        context = x[:, :, :, ctx_start:ctx_start + self.context_dim]

        if context.size(-1) != self.context_dim:
            raise ValueError(
                f"Context dim mismatch: expected {self.context_dim}, "
                f"but got {context.size(-1)}. "
                f"ctx_start={ctx_start}, x.shape={x.shape}"
            )

        # External context is global; average over nodes to avoid node-wise noise.
        context = context.mean(dim=2)  # [B, T, context_dim]
        return context

    def forward(self, batch, lap_mx=None):
        x = batch['X']
        T =  x.shape[1]
        x_pattern_list = []
        for i in range(self.s_attn_size):
            x_pattern = F.pad(
                x[:, :T + i + 1 - self.s_attn_size, :, :self.output_dim],
                (0, 0, 0, 0, self.s_attn_size - 1 - i, 0),
                "constant", 0,
            ).unsqueeze(-2)
            x_pattern_list.append(x_pattern)
        x_patterns = torch.cat(x_pattern_list, dim=-2)  # (B, T, N, s_attn_size, output_dim)

        x_pattern_list = []
        pattern_key_list = []
        for i in range(self.output_dim):
            x_pattern_list.append(self.pattern_embeddings[i](x_patterns[..., i]).unsqueeze(-1))
            pattern_key_list.append(self.pattern_embeddings[i](self.pattern_keys[..., i]).unsqueeze(-1))
        x_patterns = torch.cat(x_pattern_list, dim=-1)
        pattern_keys = torch.cat(pattern_key_list, dim=-1)

        enc = self.enc_embed_layer(x, lap_mx)

        # Innovation 2: explicit graph structural prior residual.
        enc = self._apply_structural_prior(enc)

        skip = 0
        for i, encoder_block in enumerate(self.encoder_blocks):
            enc = encoder_block(enc, x_patterns, pattern_keys, self.geo_mask, self.sem_mask)
            skip += self.skip_convs[i](enc.permute(0, 3, 2, 1))

        skip = self.end_conv1(F.relu(skip.permute(0, 3, 2, 1)))
        skip = self.end_conv2(F.relu(skip.permute(0, 3, 2, 1)))
        out = skip.permute(0, 3, 2, 1)  # [B, output_window, N, output_dim]

        if self.use_late_context and self.context_dim > 0:
            context = self._extract_global_context(batch['X'])  # [B, input_window, context_dim]
            context = self.late_context_norm(context)
            context = context.reshape(context.size(0), -1)

            delta = self.late_context_encoder(context)
            delta = self.late_context_proj(delta)
            delta = delta.view(
                delta.size(0), self.output_window, 1, self.output_dim
            )

            # Broadcast the same global context correction to all nodes.
            out = out + self.late_context_alpha * delta

        return out

    def get_loss_func(self, set_loss):
        if set_loss.lower() not in ['mae', 'mse', 'rmse', 'mape', 'logcosh', 'huber', 'quantile', 'masked_mae',
                                           'masked_mse', 'masked_rmse', 'masked_mape', 'masked_huber', 'r2', 'evar']:
            self._logger.warning('Received unrecognized train loss function, set default mae loss func.')
        if set_loss.lower() == 'mae':
            lf = loss.masked_mae_torch
        elif set_loss.lower() == 'mse':
            lf = loss.masked_mse_torch
        elif set_loss.lower() == 'rmse':
            lf = loss.masked_rmse_torch
        elif set_loss.lower() == 'mape':
            lf = loss.masked_mape_torch
        elif set_loss.lower() == 'logcosh':
            lf = loss.log_cosh_loss
        elif set_loss.lower() == 'huber':
            lf = partial(loss.huber_loss, delta=self.huber_delta)
        elif set_loss.lower() == 'quantile':
            lf = partial(loss.quantile_loss, delta=self.quan_delta)
        elif set_loss.lower() == 'masked_mae':
            lf = partial(loss.masked_mae_torch, null_val=0)
        elif set_loss.lower() == 'masked_mse':
            lf = partial(loss.masked_mse_torch, null_val=0)
        elif set_loss.lower() == 'masked_rmse':
            lf = partial(loss.masked_rmse_torch, null_val=0)
        elif set_loss.lower() == 'masked_mape':
            lf = partial(loss.masked_mape_torch, null_val=0)
        elif set_loss.lower() == 'masked_huber':
            lf = partial(loss.masked_huber_loss, delta=self.huber_delta, null_val=0)
        elif set_loss.lower() == 'r2':
            lf = loss.r2_score_torch
        elif set_loss.lower() == 'evar':
            lf = loss.explained_variance_score_torch
        else:
            lf = loss.masked_mae_torch
        return lf

    def calculate_loss_without_predict(self, y_true, y_predicted, batches_seen=None, set_loss='masked_mae'):
        lf = self.get_loss_func(set_loss=set_loss)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        if self.training:
            if batches_seen % self.step_size == 0 and self.task_level < self.output_window:
                self.task_level += 1
                self._logger.info('Training: task_level increase from {} to {}'.format(
                    self.task_level - 1, self.task_level))
                self._logger.info('Current batches_seen is {}'.format(batches_seen))
            if self.use_curriculum_learning:
                return lf(y_predicted[:, :self.task_level, :, :], y_true[:, :self.task_level, :, :])
            else:
                return lf(y_predicted, y_true)
        else:
            return lf(y_predicted, y_true)

    def calculate_loss(self, batch, batches_seen=None, lap_mx=None):
        y_true = batch['y']
        y_predicted = self.predict(batch, lap_mx)
        return self.calculate_loss_without_predict(y_true, y_predicted, batches_seen)

    def predict(self, batch, lap_mx=None):
        return self.forward(batch, lap_mx)

