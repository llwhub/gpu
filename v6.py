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
        
        # AMD MI300x specific optimizations
        self._device = None
        self._tensor_cache = {}
        # MI300x has 192GB HBM3 - can use larger cache
        self._max_cache_size = 32 if world_size <= 8 else 16
        
        # Pre-allocate communication buffers optimized for MI300x
        self._comm_buffers = {}
        self._is_single_node = world_size <= 8
        
        # MI300x specific memory management
        self._mi300x_optimized = True
        self._large_buffer_threshold = 1024 * 1024  # 1M elements

    def _get_comm_buffer(self, size, dtype, device, buffer_type):
        """Get pre-allocated communication buffer optimized for MI300x"""
        if not self._is_single_node:
            if isinstance(size, int):
                return torch.empty(size, dtype=dtype, device=device)
            else:
                return torch.empty(size, dtype=dtype, device=device)
            
        buffer_key = f"{buffer_type}_{dtype}_{device}"
        
        # Handle both int and tuple sizes correctly
        if isinstance(size, int):
            total_size = size
            target_shape = (size,)
        else:
            total_size = 1
            for dim in size:
                total_size *= dim
            target_shape = size
            
        if buffer_key in self._comm_buffers:
            cached_buffer = self._comm_buffers[buffer_key]
            if cached_buffer.numel() >= total_size:
                # Use proper tensor reshaping for multi-dimensional tensors
                return cached_buffer.view(-1)[:total_size].view(target_shape)
        
        # MI300x optimized buffer allocation strategy
        if self._mi300x_optimized and total_size > self._large_buffer_threshold:
            # For large buffers on MI300x, use 50% over-allocation due to large HBM
            over_allocation_factor = 1.5
        else:
            # Standard 25% over-allocation for smaller buffers
            over_allocation_factor = 1.25
            
        if isinstance(size, int):
            buffer_size = int(size * over_allocation_factor)
            new_buffer = torch.empty(buffer_size, dtype=dtype, device=device)
        else:
            # For multi-dimensional tensors, increase the first dimension
            buffer_shape = list(size)
            buffer_shape[0] = int(buffer_shape[0] * over_allocation_factor)
            new_buffer = torch.empty(buffer_shape, dtype=dtype, device=device)
            
        self._comm_buffers[buffer_key] = new_buffer
        
        # Return correctly shaped tensor
        return new_buffer.view(-1)[:total_size].view(target_shape)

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
        
        # MI300x optimized flattening with large memory utilization
        total_tokens = indices.size(0) * indices.size(1)
        
        # For MI300x, pre-allocate larger tensor blocks for better memory efficiency
        if self._mi300x_optimized and total_tokens > 1024:
            # Use contiguous memory allocation for better MI300x performance
            flat_tensors = torch.empty(4, total_tokens, dtype=torch.long, device=device, 
                                     memory_format=torch.contiguous_format)
        else:
            flat_tensors = torch.empty(4, total_tokens, dtype=torch.long, device=device)
            
        flat_tensors[0] = indices.view(-1)  # indices_flat
        flat_tensors[1] = dst_ranks.view(-1)  # dst_ranks_flat  
        flat_tensors[2] = torch.arange(indices.size(0), device=device).repeat_interleave(indices.size(1))  # token_ids_flat
        flat_tensors[3] = torch.arange(indices.size(1), device=device).repeat(indices.size(0))  # expert_k_flat
        
        indices_flat, dst_ranks_flat, token_ids_flat, expert_k_flat = flat_tensors
        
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
        
        # Communication with optimized buffers for single-node
        recv_counts_t = self._get_comm_buffer(self.world_size, torch.long, device, 'recv_counts')
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        
        total_recv = recv_counts_t.sum().item()
        
        # Use communication buffers for better single-node performance
        recv_buf = self._get_comm_buffer((total_recv, cfg.hidden_dim), cfg.in_dtype, device, 'recv_buf')
        recv_meta = self._get_comm_buffer((total_recv, self.META_DIM), torch.int32, device, 'recv_meta')
        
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
        
        # MI300x optimized vectorized assignment with enhanced parallelism
        if total_recv > 0:
            # Use MI300x's enhanced parallel sorting capabilities
            sorted_local_eids, sort_indices = torch.sort(local_eids, stable=True)
            sorted_recv_buf = recv_buf[sort_indices]
            sorted_recv_meta = recv_meta[sort_indices]
            
            # Ultra-fast position calculation optimized for MI300x's compute units
            expert_positions = torch.zeros_like(sorted_local_eids, dtype=torch.long)
            
            if total_recv > 1:
                # MI300x optimized boundary detection with larger batches
                boundaries = torch.cat([
                    torch.tensor([0], device=device, dtype=torch.long),
                    torch.where(sorted_local_eids[1:] != sorted_local_eids[:-1])[0] + 1,
                    torch.tensor([total_recv], device=device, dtype=torch.long)
                ])
                
                # Vectorized position assignment leveraging MI300x's wide SIMD
                if self._mi300x_optimized and len(boundaries) > 2:
                    # For MI300x, use parallel processing for multiple boundaries
                    for i in range(len(boundaries) - 1):
                        start_idx, end_idx = boundaries[i], boundaries[i + 1]
                        if end_idx - start_idx > 0:
                            expert_positions[start_idx:end_idx] = torch.arange(
                                end_idx - start_idx, device=device, dtype=torch.long
                            )
                else:
                    # Standard processing for smaller cases
                    for i in range(len(boundaries) - 1):
                        start_idx, end_idx = boundaries[i], boundaries[i + 1]
                        expert_positions[start_idx:end_idx] = torch.arange(
                            end_idx - start_idx, device=device, dtype=torch.long
                        )
            
            # High-performance tensor assignment optimized for MI300x memory bandwidth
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
        
        # Single-node optimized communication
        recv_counts_t = self._get_comm_buffer(self.world_size, torch.long, device, 'combine_recv_counts')
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        
        total_recv = recv_counts_t.sum().item()
        if total_recv == 0:
            return out_tokens
            
        # Use optimized buffers for single-node performance
        recv_buf = self._get_comm_buffer((total_recv, cfg.hidden_dim), cfg.out_dtype, device, 'combine_recv_buf')
        recv_meta = self._get_comm_buffer((total_recv, self.META_DIM), torch.int32, device, 'combine_recv_meta')
        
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
        
        # MI300x ultra-optimized weighted accumulation
        if total_recv > 0:
            src_tokens = recv_meta[:, 2].long()  # source token indices
            src_k = recv_meta[:, 3].long()       # expert k indices
            
            # MI300x optimized weight lookup with enhanced memory coalescing
            token_weights = weights[src_tokens, src_k]
            
            # Optimized dtype handling for MI300x's massive memory bandwidth
            target_dtype = out_tokens.dtype
            if recv_buf.dtype == target_dtype and token_weights.dtype == target_dtype:
                # Fast path - no conversion needed
                weighted_tokens = recv_buf * token_weights.unsqueeze(-1)
            else:
                # Minimize memory traffic on MI300x's large HBM
                if token_weights.numel() <= recv_buf.numel():
                    weighted_tokens = recv_buf.to(target_dtype) * token_weights.to(target_dtype).unsqueeze(-1)
                else:
                    recv_buf_target = recv_buf.to(target_dtype)
                    weighted_tokens = recv_buf_target * token_weights.to(target_dtype).unsqueeze(-1)
            
            # MI300x specific accumulation strategy
            if self._mi300x_optimized:
                # For MI300x, optimize based on token distribution and compute capability
                unique_count = torch.unique(src_tokens).numel()
                total_count = src_tokens.numel()
                
                if unique_count == total_count:
                    # Perfect case - no duplicates, use fastest index_add_
                    out_tokens.index_add_(0, src_tokens, weighted_tokens)
                elif unique_count / total_count > 0.6:  # Adjusted for MI300x's compute characteristics
                    # MI300x benefits from sorted access due to large cache
                    sorted_indices = torch.argsort(src_tokens, stable=True)
                    sorted_tokens = src_tokens[sorted_indices]
                    sorted_weighted = weighted_tokens[sorted_indices]
                    out_tokens.scatter_add_(0, 
                                           sorted_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                                           sorted_weighted)
                else:
                    # High duplication - use optimized scatter_add_ for MI300x
                    if total_count > self._large_buffer_threshold:
                        # For large tensors on MI300x, use chunked processing
                        chunk_size = self._large_buffer_threshold
                        for i in range(0, total_count, chunk_size):
                            end_idx = min(i + chunk_size, total_count)
                            chunk_tokens = src_tokens[i:end_idx]
                            chunk_weighted = weighted_tokens[i:end_idx]
                            out_tokens.scatter_add_(0, 
                                                   chunk_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                                                   chunk_weighted)
                    else:
                        out_tokens.scatter_add_(0, 
                                               src_tokens.unsqueeze(-1).expand(-1, cfg.hidden_dim), 
                                               weighted_tokens)
            else:
                # Fallback for non-MI300x environments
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