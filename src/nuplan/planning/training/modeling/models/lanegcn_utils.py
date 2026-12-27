from math import gcd
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.nn import functional as F


class GraphAttention(nn.Module):
    """
    Graph attention module to pool features from source nodes to destination nodes.

    Given a destination node i, we aggregate the features from nearby source nodes j whose L2
    distance from the destination node i is smaller than a threshold.

    This graph attention module follows the implementation in LaneGCN and is slightly different
    from the one in Graph Attention Networks.

    Compared to the open-sourced LaneGCN, this implementation omitted a few LayerNorm operations
    after some layers.
    """

    def __init__(self, src_feature_len: int, dst_feature_len: int, dist_threshold: float):
        """
        Initialize the model.
        :param src_feature_len: source node feature length.
        :param dst_feature_len: destination node feature length.
        :param dist_threshold: Distance threshold in meters. Only node information is aggregated if the destination
                               nodes are within this distance threshold from the source nodes.
        """
        super().__init__()
        self.dist_threshold = dist_threshold

        self.src_encoder = nn.Sequential(
            nn.Linear(src_feature_len, src_feature_len),
            nn.ReLU(inplace=True),
        )

        self.dst_encoder = nn.Sequential(
            nn.Linear(dst_feature_len, dst_feature_len),
            nn.ReLU(inplace=True),
        )

        # Just use the destination node feature length as the edge distance feature length.
        edge_dist_feature_len = dst_feature_len
        self.edge_dist_encoder = nn.Sequential(
            nn.Linear(2, edge_dist_feature_len),
            nn.ReLU(inplace=True),
        )

        edge_input_feature_len = src_feature_len + edge_dist_feature_len + dst_feature_len
        edge_output_feature_len = dst_feature_len
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_feature_len, edge_output_feature_len),
            nn.ReLU(inplace=True),
            nn.Linear(edge_output_feature_len, edge_output_feature_len),
        )

        self.dst_feature_norm = nn.LayerNorm(dst_feature_len)

        self.output_linear = nn.Linear(dst_feature_len, dst_feature_len)

    def forward(
        self,
        src_node_features: torch.Tensor,
        src_node_pos: torch.Tensor,
        dst_node_features: torch.Tensor,
        dst_node_pos: torch.Tensor,
    ) -> torch.Tensor:
        """
        Graph attention module to pool features from source nodes to destination nodes.
        :param src_node_features: <torch.FloatTensor: num_src_nodes, src_node_feature_len>. Source node features.
        :param src_node_pos: <torch.FloatTensor: num_src_nodes, 2>. Source node (x, y) positions.
        :param dst_node_features: <torch.FloatTensor: num_dst_nodes, dst_node_feature_len>. Destination node features.
        :param dst_node_pos: <torch.FloatTensor: num_dst_nodes, 2>. Destination node (x, y) positions.
        :return: <torch.FloatTensor: num_dst_nodes, dst_node_feature_len>. Output destination node features.
        """
        # Find (src, dst) node pairs that are within the distance threshold,
        # and they form the edges of the graph.
        # src_dst_dist.shape is (num_src_nodes, num_dst_nodes).
        src_dst_dist = torch.linalg.vector_norm(src_node_pos.view(-1, 1, 2) - dst_node_pos.view(1, -1, 2), dim=-1)
        src_dst_dist_mask = src_dst_dist <= self.dist_threshold

        # The shape of edge_src_dist_pairs is (num_edges, 2).
        edge_src_dist_pairs = src_dst_dist_mask.nonzero(as_tuple=False)
        edge_src_idx = edge_src_dist_pairs[:, 0]
        edge_dst_idx = edge_src_dist_pairs[:, 1]

        src_node_encoded_features = self.src_encoder(src_node_features)
        dst_node_encoded_features = self.dst_encoder(dst_node_features)

        # edge_src_features.shape is (num_edges, edge_src_feature_len).
        edge_src_features = src_node_encoded_features[edge_src_idx]
        edge_dst_features = dst_node_encoded_features[edge_dst_idx]
        # edge_src_pos.shape is (num_edges, 2).
        edge_src_pos = src_node_pos[edge_src_idx]
        edge_dst_pos = dst_node_pos[edge_dst_idx]
        edge_dist = self.edge_dist_encoder(edge_src_pos - edge_dst_pos)
        edge_input_features = torch.cat([edge_src_features, edge_dist, edge_dst_features], dim=-1)
        edge_output_features = self.edge_encoder(edge_input_features)

        # Aggregate the edge features.
        dst_node_output_features = dst_node_encoded_features.clone()
        dst_node_output_features.index_add_(0, edge_dst_idx, edge_output_features)

        # Normalize the feature dimension after adding the edge features and apply activation.
        dst_node_output_features = self.dst_feature_norm(dst_node_output_features)
        dst_node_output_features = F.relu(dst_node_output_features, inplace=True)

        # One more linear layer.
        dst_node_output_features = self.output_linear(dst_node_output_features)

        # Add residual connection and do a final activation at the end.
        dst_node_output_features += dst_node_features
        dst_node_output_features = F.relu(dst_node_output_features, inplace=True)

        return dst_node_output_features


def _run_graph_attention_stack(
    layers: nn.ModuleList,
    src_feat: torch.Tensor,
    src_pos: torch.Tensor,
    dst_feat: torch.Tensor,
    dst_pos: torch.Tensor,
) -> torch.Tensor:
    for layer in layers:
        dst_feat = layer(src_feat, src_pos, dst_feat, dst_pos)
    return dst_feat


def _build_fusion_net(
    feat_len: int,
    scales: range,
    num_blocks: int,
    num_groups: int,
    norm_key: str,
    proj_key: str,
) -> nn.ModuleDict:
    keys = ["center", norm_key, proj_key, *(f"{p}{s}" for s in scales for p in ("pre", "suc"))]
    net: Dict[str, nn.ModuleList] = {}
    for key in keys:
        if key == norm_key:
            mods = [nn.GroupNorm(gcd(num_groups, feat_len), feat_len) for _ in range(num_blocks)]
        elif key == proj_key:
            mods = [LinearWithGroupNorm(feat_len, feat_len, num_groups=num_groups, activation=False) for _ in range(num_blocks)]
        else:
            mods = [nn.Linear(feat_len, feat_len, bias=False) for _ in range(num_blocks)]
        net[key] = nn.ModuleList(mods)
    return nn.ModuleDict(net)


def _run_fusion_blocks(
    fusion_net: nn.ModuleDict,
    x: torch.Tensor,
    scales: range,
    norm_key: str,
    proj_key: str,
    relu: nn.Module,
    get_edges: Any,
) -> torch.Tensor:
    residual = x
    for idx in range(len(fusion_net["center"])):
        temp = fusion_net["center"][idx](x)
        for s in scales:
            for prefix in ("pre", "suc"):
                src_idx, dst_idx = get_edges(prefix, s)
                temp.index_add_(0, dst_idx, fusion_net[f"{prefix}{s}"][idx](x[src_idx]))
        x = relu(fusion_net[norm_key][idx](temp))
        x = fusion_net[proj_key][idx](x)
        x = relu(x + residual)
        residual = x
    return x


class Actor2LaneAttention(nn.Module):
    """Actor-to-Lane attention module."""

    def __init__(
        self,
        actor_feature_len: int,
        lane_feature_len: int,
        num_attention_layers: int,
        dist_threshold_m: float,
        num_groups: int = 1,
    ) -> None:
        super().__init__()
        self.lane_meta = LinearWithGroupNorm(
            lane_feature_len + 6, lane_feature_len, num_groups=num_groups, activation=False
        )
        self.attention_layers = nn.ModuleList(
            GraphAttention(actor_feature_len, lane_feature_len, dist_threshold_m) for _ in range(num_attention_layers)
        )

    def forward(
        self,
        actor_features: torch.Tensor,
        actor_centers: torch.Tensor,
        lane_features: torch.Tensor,
        lane_meta: torch.Tensor,
        lane_centers: torch.Tensor,
    ) -> torch.Tensor:
        lane_features = self.lane_meta(torch.cat((lane_features, lane_meta), dim=1))
        return _run_graph_attention_stack(
            self.attention_layers, actor_features, actor_centers, lane_features, lane_centers
        )


class Lane2ActorAttention(nn.Module):
    """Lane-to-Actor attention module."""

    def __init__(
        self, lane_feature_len: int, actor_feature_len: int, num_attention_layers: int, dist_threshold_m: float
    ) -> None:
        super().__init__()
        self.attention_layers = nn.ModuleList(
            GraphAttention(lane_feature_len, actor_feature_len, dist_threshold_m) for _ in range(num_attention_layers)
        )

    def forward(
        self,
        lane_features: torch.Tensor,
        lane_centers: torch.Tensor,
        actor_features: torch.Tensor,
        actor_centers: torch.Tensor,
    ) -> torch.Tensor:
        return _run_graph_attention_stack(
            self.attention_layers, lane_features, lane_centers, actor_features, actor_centers
        )


class Actor2ActorAttention(nn.Module):
    """Actor-to-Actor attention module."""

    def __init__(self, actor_feature_len: int, num_attention_layers: int, dist_threshold_m: float) -> None:
        super().__init__()
        self.attention_layers = nn.ModuleList(
            GraphAttention(actor_feature_len, actor_feature_len, dist_threshold_m) for _ in range(num_attention_layers)
        )

    def forward(self, actor_features: torch.Tensor, actor_centers: torch.Tensor) -> torch.Tensor:
        return _run_graph_attention_stack(
            self.attention_layers, actor_features, actor_centers, actor_features, actor_centers
        )


class LaneNet(nn.Module):
    """Lane feature extractor with multi-scale LaneConv residual blocks."""

    def __init__(
        self,
        lane_input_len: int,
        lane_feature_len: int,
        num_scales: int,
        num_residual_blocks: int,
        is_map_feat: bool,
        num_groups: int = 1,
    ) -> None:
        super().__init__()
        self.is_map_feat = is_map_feat
        self.num_scales = num_scales
        self.num_residual_blocks = num_residual_blocks

        self.input = nn.Sequential(
            nn.Linear(lane_input_len, lane_feature_len),
            nn.ReLU(inplace=True),
            LinearWithGroupNorm(lane_feature_len, lane_feature_len, num_groups=num_groups, activation=False),
        )
        self._seg = nn.Sequential(
            nn.Linear(lane_input_len, lane_feature_len),
            nn.ReLU(inplace=True),
            LinearWithGroupNorm(lane_feature_len, lane_feature_len, num_groups=num_groups, activation=False),
        )
        self._relu = nn.ReLU(inplace=True)
        self.fusion_net = _build_fusion_net(
            lane_feature_len, range(1, num_scales + 1), num_residual_blocks, num_groups, "group_norm", "linear_w_group_norm"
        )

    def forward(self, coords: torch.Tensor, conns: torch.Tensor) -> torch.FloatTensor:
        lane_features = self._relu(self.input(coords.mean(axis=1)) + self._seg(coords[:, 1] - coords[:, 0]))
        lane_features = _run_fusion_blocks(
            self.fusion_net,
            lane_features,
            range(1, self.num_scales + 1),
            "group_norm",
            "linear_w_group_norm",
            self._relu,
            lambda p, s: (conns[s][:, 1], conns[s][:, 0]) if p == "pre" else (conns[s][:, 0], conns[s][:, 1]),
        )
        return torch.max(lane_features, 0, keepdim=True)[0] if self.is_map_feat else lane_features


class Lane2Lane(nn.Module):
    """The lane to lane block propagates information over lane graphs and updates the lane feature."""

    def __init__(
        self,
        lane_feature_len: int,
        num_scales: int,
        num_res_blocks: int,
        num_groups: int = 1,
    ) -> None:
        super().__init__()
        self._num_scales = num_scales
        self.fusion_net = _build_fusion_net(
            lane_feature_len, range(num_scales), num_res_blocks, num_groups, "normalize", "center2"
        )
        self._relu = nn.ReLU(inplace=True)

    def forward(
        self, lane_features: torch.FloatTensor, lane_graph: Dict[str, Dict[str, torch.Tensor]]
    ) -> torch.FloatTensor:
        return _run_fusion_blocks(
            self.fusion_net,
            lane_features,
            range(self._num_scales),
            "normalize",
            "center2",
            self._relu,
            lambda p, k: (
                (lane_graph["n_hop_pre"][str(k)], lane_graph["suc"][str(k)])
                if p == "pre"
                else (lane_graph["n_hop_suc"][str(k)], lane_graph["pre"][str(k)])
            ),
        )


class LinearWithGroupNorm(nn.Module):
    """Linear layer with group normalization activation used in LaneGCN."""

    def __init__(self, n_in: int, n_out: int, num_groups: int = 32, activation: bool = True) -> None:
        """
        Initialize layer.
        :param n_in: Number of input channels.
        :param n_out: Number of output channels.
        :param num_groups: Number of groups for GroupNorm.
        :param activation: Boolean indicating whether to apply ReLU activation.
        """
        super().__init__()

        self.linear = nn.Linear(n_in, n_out, bias=False)
        self.norm = nn.GroupNorm(gcd(num_groups, n_out), n_out)
        self.relu = nn.ReLU(inplace=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply linear layer to input tensor.
        :param x: Input tensor.
        :return: Output of linear layer.
        """
        out = self.linear(x)
        out = self.norm(out)

        if self.activation:
            out = self.relu(out)

        return out
