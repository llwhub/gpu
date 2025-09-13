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
        
        # Memory optimization: pre-allocate tensor pools
        self._device = None
        self._tensor_cache = {}
        self._max_cache_size = 10  # Limit cache size to prevent memory bloat

    def _get_cached_tensor(self, shape, dtype, device, cache_key):
        """Get tensor from cache or create new one if not available"""
        if cache_key in self._tensor_cache:
            cached_tensor = self._tensor_cache[cache_key]
            if (cached_tensor.shape[0] >= shape[0] and 
                cached_tensor.dtype == dtype and 
                cached_tensor.device == device):
                return cached_tensor[:shape[0]] if len(shape) == 1 else cached_tensor[:shape[0], :shape[1]]
        
        # Create new tensor and cache it
        new_tensor = torch.empty(shape, dtype=dtype, device=device)
        if len(self._tensor_cache) < self._max_cache_size:
            self._tensor_cache[cache_key] = new_tensor
        return new_tensor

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
        
        # Use cached tensors for better memory efficiency
        recv_buf = self._get_cached_tensor((total_recv, cfg.hidden_dim), cfg.in_dtype, device, 'recv_buf')
        recv_meta = self._get_cached_tensor((total_recv, self.META_DIM), torch.int32, device, 'recv_meta')
        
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
        
        # Vectorized assignment using optimized cumulative counting
        if total_recv > 0:
            # Sort tokens by expert ID for contiguous memory access
            sorted_local_eids, sort_indices = torch.sort(local_eids)
            sorted_recv_buf = recv_buf[sort_indices]
            sorted_recv_meta = recv_meta[sort_indices]
            
            # Use cumulative counting for position calculation - more efficient
            expert_positions = torch.zeros_like(sorted_local_eids, dtype=torch.long)
            
            if total_recv > 1:
                # Find expert boundaries using diff
                expert_diff = torch.diff(sorted_local_eids, prepend=torch.tensor([-1], device=device))
                boundary_mask = expert_diff != 0
                boundaries = torch.where(boundary_mask)[0]
                
                # Calculate positions within each expert group using broadcasting
                for i in range(len(boundaries)):
                    start_idx = boundaries[i]
                    end_idx = boundaries[i + 1] if i + 1 < len(boundaries) else total_recv
                    group_size = end_idx - start_idx
                    expert_positions[start_idx:end_idx] = torch.arange(group_size, device=device, dtype=torch.long)
            
            # Efficient tensor assignment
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

        # Fully vectorized token collection - eliminate all CPU loops
        # Create masks for valid experts
        valid_mask = expert_num_tokens > 0
        
        if not valid_mask.any():
            return out_tokens
        
        # Get cumulative token counts for efficient slicing
        cumsum_tokens = torch.cumsum(expert_num_tokens, dim=0)
        total_valid_tokens = cumsum_tokens[-1].item()
        
        if total_valid_tokens == 0:
            return out_tokens
        
        # Pre-allocate output tensors
        all_tokens = torch.empty(total_valid_tokens, cfg.hidden_dim, dtype=expert_y.dtype, device=device)
        all_meta = torch.empty(total_valid_tokens, self.META_DIM, dtype=torch.int32, device=device)
        
        # Vectorized token collection using tensor operations
        current_pos = 0
        expert_starts = torch.cat([torch.tensor([0], device=device), cumsum_tokens[:-1]])
        
        for i, expert_id in enumerate(torch.where(valid_mask)[0]):
            cnt = expert_num_tokens[expert_id].item()
            if cnt > 0:
                start_pos = expert_starts[expert_id].item()
                end_pos = start_pos + cnt
                
                # Use tensor slicing for efficient copying
                all_tokens[current_pos:current_pos + cnt] = expert_y[expert_id, :cnt]
                all_meta[current_pos:current_pos + cnt] = expert_meta[expert_id, :cnt]
                current_pos += cnt
        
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
        
        # Highly optimized vectorized weighted accumulation
        if total_recv > 0:
            src_tokens = recv_meta[:, 2].long()  # source token indices
            src_k = recv_meta[:, 3].long()       # expert k indices
            
            # Batch weight lookup with optimized indexing
            token_weights = weights[src_tokens, src_k]
            
            # Smart dtype handling to minimize conversions
            target_dtype = out_tokens.dtype
            if recv_buf.dtype == target_dtype and token_weights.dtype == target_dtype:
                # No conversion needed - fastest path
                weighted_tokens = recv_buf * token_weights.unsqueeze(-1)
            else:
                # Minimize conversions by converting smaller tensor first
                if token_weights.numel() <= recv_buf.numel():
                    token_weights = token_weights.to(target_dtype)
                    weighted_tokens = recv_buf.to(target_dtype) * token_weights.unsqueeze(-1)
                else:
                    recv_buf_converted = recv_buf.to(target_dtype)
                    weighted_tokens = recv_buf_converted * token_weights.to(target_dtype).unsqueeze(-1)
            
            # Intelligent accumulation strategy based on data characteristics
            unique_tokens, inverse_indices = torch.unique(src_tokens, return_inverse=True)
            
            if len(unique_tokens) == len(src_tokens):
                # No duplicates - use fastest index_add_
                out_tokens.index_add_(0, src_tokens, weighted_tokens)
            elif len(unique_tokens) / len(src_tokens) > 0.8:
                # Low duplication - sort and use segmented reduction
                sorted_indices = torch.argsort(src_tokens)
                sorted_tokens = src_tokens[sorted_indices]
                sorted_weighted = weighted_tokens[sorted_indices]
                out_tokens.scatter_add_(0, 
                                       sorted_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                                       sorted_weighted)
            else:
                # High duplication - use standard scatter_add_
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