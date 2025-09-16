import torch
import torch.distributed as dist
from task import input_t, output_t
import torch.nn.functional as F


# ---------------- All2All pytorch impl ----------------
class PyTorchAllToAll:
    META_DIM = 5  # global_exp, src_rank, src_token, src_k, pad

    def __init__(self, cfg, rank: int, world_size: int):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        # num experts per rank
        self.num_local_experts = cfg.num_experts // world_size
        # max recv tokens per rank
        self.max_recv = cfg.max_num_tokens * world_size

    # ---------- dispatch ----------
    def dispatch(self, dp_x: torch.Tensor, indices: torch.Tensor):
        device = dp_x.device
        cfg = self.cfg
        
        # Vectorized computation for destination ranks
        dst_ranks = indices // self.num_local_experts  # Shape: [num_tokens, topk]
        
        # Flatten for efficient processing
        indices_flat = indices.view(-1)  # [num_tokens * topk]
        # 下标是token的索引位置，value是rank的位置
        dst_ranks_flat = dst_ranks.view(-1)  # [num_tokens * topk]
        # token的在原indices的维度下标
        token_ids_flat = torch.arange(indices.size(0), device=device).repeat_interleave(indices.size(1))
        # 专家下标的列表，专家选择的k在原indices的维度下标
        expert_k_flat = torch.arange(indices.size(1), device=device).repeat(indices.size(0))
        
        # Use bincount for efficient counting
        # 每个rank的token数
        send_counts_t = torch.bincount(dst_ranks_flat, minlength=self.world_size).long()
        
        # Sort by destination rank for efficient gathering
        # 按照rank值返回的token的下标的的顺序
        sort_indices = torch.argsort(dst_ranks_flat)
        #
        # 原维度下标列表，经过rank排序的
        sorted_token_ids = token_ids_flat[sort_indices]
        # 排序后的rank列表
        sorted_dst_ranks = dst_ranks_flat[sort_indices]
        # 专家id列表
        sorted_expert_ids = indices_flat[sort_indices]
        # 专家下标的列表
        sorted_expert_k = expert_k_flat[sort_indices]
        
        # Gather tokens efficiently
        # token数据列表，排序后
        send_buf = dp_x[sorted_token_ids]
        
        # Create metadata tensor efficiently with consistent int32 dtype
        send_meta = torch.stack([
            sorted_expert_ids.int(),
            torch.full_like(sorted_expert_ids, self.rank, dtype=torch.int32),
            sorted_token_ids.int(),
            sorted_expert_k.int(),
            torch.zeros_like(sorted_expert_ids, dtype=torch.int32)
        ], dim=1)  # [total_tokens, META_DIM]
        
        #数量数据缓存
        recv_counts_t = torch.empty(self.world_size, dtype=torch.long, device=device)

        # GPU之间同步相互会给对方多少个token
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        # 计算接收的token数
        total_recv = recv_counts_t.sum().item()
        # 准备接收token的缓冲区
        recv_buf = torch.empty(total_recv, cfg.hidden_dim, dtype=cfg.in_dtype, device=device)

        recv_meta = torch.empty(total_recv, self.META_DIM, dtype=torch.int32, device=device)
        
        # 接收数据
        dist.all_to_all_single(
            recv_buf, send_buf,
            output_split_sizes=recv_counts_t.tolist(),
            input_split_sizes=send_counts_t.tolist(),
        )
        # 接收元数据
        
        dist.all_to_all_single(
            recv_meta.view(-1), send_meta.view(-1),
            output_split_sizes=[c * self.META_DIM for c in recv_counts_t.tolist()],
            input_split_sizes=[c * self.META_DIM for c in send_counts_t.tolist()],
        )
        
        # Vectorized expert assignment
        global_eids = recv_meta[:, 0]
        local_eids = global_eids % self.num_local_experts
        
        # Use scatter operations for efficient assignment
        # 专家数量
        expert_num_tokens = torch.bincount(local_eids, minlength=self.num_local_experts).int()
        
        # Pre-allocate expert tensors
        expert_x = torch.zeros(
            (self.num_local_experts, self.max_recv, cfg.hidden_dim),
            dtype=cfg.in_dtype, device=device,
        )
        expert_meta = torch.zeros(
            (self.num_local_experts, self.max_recv, self.META_DIM),
            dtype=torch.int32, device=device,
        )
        
        # Vectorized assignment using scatter
        if total_recv > 0:
            # Calculate positions for each expert with correct dtype
            expert_positions = torch.zeros_like(local_eids, dtype=torch.long)
            for i in range(self.num_local_experts):
                mask = (local_eids == i)
                if mask.any():
                    expert_positions[mask] = torch.arange(mask.sum().item(), device=device, dtype=torch.long)
            
            # Use advanced indexing for efficient assignment
            expert_x[local_eids, expert_positions] = recv_buf
            expert_meta[local_eids, expert_positions] = recv_meta
        
        return expert_num_tokens, expert_x, expert_meta

    # ---------- combine ----------
    def combine(
        self,
        out_tokens: torch.Tensor,  # output, (max num tokens, token dim)
        weights: torch.Tensor,  # topk weight
        expert_meta: torch.Tensor,  # input
        expert_y: torch.Tensor,  # input, (num_local_experts, max_num_tokens * num_dp, token_dim)
        expert_num_tokens: torch.Tensor,
    ):  # input
        device = out_tokens.device
        cfg = self.cfg

        # Collect valid tokens and metadata efficiently
        valid_tokens = []
        valid_meta = []
        
        for local_eid in range(self.num_local_experts):
            cnt = expert_num_tokens[local_eid].item()
            if cnt > 0:
                valid_tokens.append(expert_y[local_eid, :cnt])
                valid_meta.append(expert_meta[local_eid, :cnt])
        
        if not valid_tokens:
            return out_tokens
            
        # Concatenate all valid tokens and metadata
        all_tokens = torch.cat(valid_tokens, dim=0)  # [total_valid_tokens, hidden_dim]
        all_meta = torch.cat(valid_meta, dim=0)      # [total_valid_tokens, META_DIM]
        
        # Extract destination ranks efficiently with correct dtype
        dst_ranks = all_meta[:, 1].long()  # source rank becomes destination
        
        # Use bincount for efficient counting
        send_counts_t = torch.bincount(dst_ranks, minlength=self.world_size).long()
        
        # Sort by destination rank for efficient gathering
        sort_indices = torch.argsort(dst_ranks)
        send_buf = all_tokens[sort_indices]
        send_meta = all_meta[sort_indices]
        
        # Communication
        recv_counts_t = torch.empty(self.world_size, dtype=torch.long, device=device)
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        
        total_recv = recv_counts_t.sum().item()
        if total_recv == 0:
            return out_tokens
            
        recv_buf = torch.empty(total_recv, cfg.hidden_dim, dtype=cfg.out_dtype, device=device)
        recv_meta = torch.empty(total_recv, self.META_DIM, dtype=torch.int32, device=device)
        
        dist.all_to_all_single(
            recv_buf, send_buf,
            output_split_sizes=recv_counts_t.tolist(),
            input_split_sizes=send_counts_t.tolist(),
        )
        
        dist.all_to_all_single(
            recv_meta.view(-1), send_meta.view(-1),
            output_split_sizes=[c * self.META_DIM for c in recv_counts_t.tolist()],
            input_split_sizes=[c * self.META_DIM for c in send_counts_t.tolist()],
        )
        
        # Vectorized weighted accumulation
        src_tokens = recv_meta[:, 2]  # source token indices
        src_k = recv_meta[:, 3]       # expert k indices
        
        # Get weights efficiently
        token_weights = weights[src_tokens, src_k].to(torch.float32)
        weighted_tokens = recv_buf.to(torch.float32) * token_weights.unsqueeze(-1)
        
        # Use scatter_add for efficient accumulation with consistent dtypes
        out_tokens.scatter_add_(0, 
                               src_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                               weighted_tokens.to(out_tokens.dtype))
        
        return out_tokens


def custom_kernel(data: input_t) -> output_t:
    cfg, rank_data, rank, world_size = data
    torch.cuda.set_device(rank)

    ata = PyTorchAllToAll(cfg, rank, world_size)
    # rank_Data.indices是每个token选择的专家id
    expert_num, expert_x, expert_meta = ata.dispatch(rank_data.x, rank_data.indices)
    expert_y = expert_x.to(cfg.out_dtype) * (1 + rank)
    y = torch.zeros(
        cfg.max_num_tokens,
        cfg.hidden_dim,
        dtype=cfg.out_dtype,
        device=rank_data.x.device,
    )

    ata.combine(y, rank_data.weights, expert_meta, expert_y, expert_num)

    return y[: rank_data.num_tokens]