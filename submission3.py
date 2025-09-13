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
        
        # Pre-allocate frequently used tensors for memory efficiency
        self._rank_tensor = None
        self._device = None

    # ---------- dispatch ----------
    def dispatch(self, dp_x: torch.Tensor, indices: torch.Tensor):
        device = dp_x.device
        cfg = self.cfg
        
        # Vectorized computation for destination ranks
        dst_ranks = indices // self.num_local_experts  # Shape: [num_tokens, topk]
        
        # Flatten for efficient processing
        indices_flat = indices.view(-1)  # [num_tokens * topk]
        dst_ranks_flat = dst_ranks.view(-1)  # [num_tokens * topk]
        token_ids_flat = torch.arange(indices.size(0), device=device).repeat_interleave(indices.size(1))
        expert_k_flat = torch.arange(indices.size(1), device=device).repeat(indices.size(0))
        
        # Use bincount for efficient counting
        send_counts_t = torch.bincount(dst_ranks_flat, minlength=self.world_size).long()
        
        # Sort by destination rank for efficient gathering
        sort_indices = torch.argsort(dst_ranks_flat)
        sorted_token_ids = token_ids_flat[sort_indices]
        sorted_dst_ranks = dst_ranks_flat[sort_indices]
        sorted_expert_ids = indices_flat[sort_indices]
        sorted_expert_k = expert_k_flat[sort_indices]
        
        # Gather tokens efficiently
        send_buf = dp_x[sorted_token_ids]
        
        # Create metadata tensor efficiently with consistent int32 dtype
        send_meta = torch.stack([
            sorted_expert_ids.int(),
            torch.full_like(sorted_expert_ids, self.rank, dtype=torch.int32),
            sorted_token_ids.int(),
            sorted_expert_k.int(),
            torch.zeros_like(sorted_expert_ids, dtype=torch.int32)
        ], dim=1)  # [total_tokens, META_DIM]
        
        # Communication
        recv_counts_t = torch.empty(self.world_size, dtype=torch.long, device=device)
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        
        total_recv = recv_counts_t.sum().item()
        recv_buf = torch.empty(total_recv, cfg.hidden_dim, dtype=cfg.in_dtype, device=device)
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
        
        # Vectorized expert assignment
        global_eids = recv_meta[:, 0]
        local_eids = global_eids % self.num_local_experts
        
        # Use scatter operations for efficient assignment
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
        
        # Vectorized assignment using scatter - fully optimized
        if total_recv > 0:
            # Calculate positions for each expert using cumulative counting - no loops
            sorted_local_eids, sort_indices = torch.sort(local_eids)
            sorted_recv_buf = recv_buf[sort_indices]
            sorted_recv_meta = recv_meta[sort_indices]
            
            # Calculate cumulative positions within each expert group
            expert_positions = torch.zeros_like(sorted_local_eids, dtype=torch.long)
            if total_recv > 1:
                # Find where expert ID changes
                expert_changes = torch.cat([
                    torch.tensor([0], device=device, dtype=torch.long),
                    torch.where(sorted_local_eids[1:] != sorted_local_eids[:-1])[0] + 1,
                    torch.tensor([total_recv], device=device, dtype=torch.long)
                ])
                
                # Calculate positions within each expert group
                for i in range(len(expert_changes) - 1):
                    start_idx = expert_changes[i]
                    end_idx = expert_changes[i + 1]
                    expert_positions[start_idx:end_idx] = torch.arange(end_idx - start_idx, device=device, dtype=torch.long)
            
            # Use advanced indexing for efficient assignment
            expert_x[sorted_local_eids, expert_positions] = sorted_recv_buf
            expert_meta[sorted_local_eids, expert_positions] = sorted_recv_meta
        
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

        # Collect valid tokens and metadata efficiently - vectorized approach
        # Create masks for valid experts
        valid_mask = expert_num_tokens > 0
        
        if not valid_mask.any():
            return out_tokens
        
        # Get valid expert indices
        valid_expert_ids = torch.where(valid_mask)[0]
        
        # Pre-calculate total number of valid tokens
        total_valid_tokens = expert_num_tokens[valid_mask].sum().item()
        
        if total_valid_tokens == 0:
            return out_tokens
        
        # Pre-allocate tensors for efficiency
        all_tokens = torch.empty(total_valid_tokens, cfg.hidden_dim, dtype=expert_y.dtype, device=device)
        all_meta = torch.empty(total_valid_tokens, self.META_DIM, dtype=torch.int32, device=device)
        
        # Vectorized collection using advanced indexing
        current_idx = 0
        for expert_id in valid_expert_ids:
            cnt = expert_num_tokens[expert_id].item()
            if cnt > 0:
                end_idx = current_idx + cnt
                all_tokens[current_idx:end_idx] = expert_y[expert_id, :cnt]
                all_meta[current_idx:end_idx] = expert_meta[expert_id, :cnt]
                current_idx = end_idx
        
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
        
        # Optimized vectorized weighted accumulation
        if total_recv > 0:
            src_tokens = recv_meta[:, 2].long()  # source token indices
            src_k = recv_meta[:, 3].long()       # expert k indices
            
            # Batch weight lookup for efficiency
            token_weights = weights[src_tokens, src_k]
            
            # Direct computation without intermediate float32 conversion when possible
            if recv_buf.dtype == out_tokens.dtype and token_weights.dtype == out_tokens.dtype:
                weighted_tokens = recv_buf * token_weights.unsqueeze(-1)
            else:
                # Only convert when necessary for dtype consistency
                weighted_tokens = (recv_buf.to(out_tokens.dtype) * 
                                 token_weights.to(out_tokens.dtype).unsqueeze(-1))
            
            # Use index_add_ for better performance when possible
            if torch.all(torch.bincount(src_tokens, minlength=out_tokens.size(0)) <= 1):
                # No duplicate indices, use faster index_add_
                out_tokens.index_add_(0, src_tokens, weighted_tokens)
            else:
                # Duplicate indices exist, use scatter_add_
                out_tokens.scatter_add_(0, 
                                       src_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                                       weighted_tokens)
        
        return out_tokens


def custom_kernel(data: input_t) -> output_t:
    cfg, rank_data, rank, world_size = data
    torch.cuda.set_device(rank)

    ata = PyTorchAllToAll(cfg, rank, world_size)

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