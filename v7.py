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

        # Performance optimizations
        self._device = None
        self._tensor_cache = {}
        self._max_cache_size = 32 if world_size <= 8 else 16

        # Pre-allocate communication buffers
        self._comm_buffers = {}
        self._is_single_node = world_size <= 8

        # GPU memory management optimizations
        self._large_buffer_threshold = 1024 * 1024  # 1M elements

        # Advanced optimizations
        self._use_fused_ops = True
        self._enable_async_comm = world_size > 8
        self._memory_pool = {}

        # Precompute frequently used tensors
        self._precomputed_ranges = {}
        self._warmup_done = False

        # Warmup for better performance
        self._warmup_iterations = 3

    def _warmup(self, device):
        """Warmup GPU kernels and allocate persistent buffers"""
        if self._warmup_done:
            return

        # Pre-warm GPU kernels with dummy operations
        dummy_size = min(1024, self.max_recv)
        dummy_tensor = torch.randn(dummy_size, self.cfg.hidden_dim, device=device, dtype=self.cfg.in_dtype)

        # Warm up common operations
        for _ in range(self._warmup_iterations):
            # Warm up sorting
            dummy_indices = torch.randperm(dummy_size, device=device)
            torch.argsort(dummy_indices)

            # Warm up bincount
            torch.bincount(dummy_indices % self.world_size, minlength=self.world_size)

            # Warm up tensor operations
            dummy_tensor.sum()
            dummy_tensor * 2.0

        self._warmup_done = True

    def _get_comm_buffer(self, size, dtype, device, buffer_type):
        """Get pre-allocated communication buffer for better performance"""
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
                if isinstance(size, int):
                    return cached_buffer[:size].contiguous()
                else:
                    return cached_buffer.view(target_shape).contiguous()

        # Create new buffer with some extra space for future use
        buffer_size = max(total_size, 1024)  # Minimum buffer size
        if isinstance(size, int):
            new_buffer = torch.empty(buffer_size, dtype=dtype, device=device)
            self._comm_buffers[buffer_key] = new_buffer
            return new_buffer[:size].contiguous()
        else:
            # For multi-dimensional tensors, flatten and reshape
            new_buffer = torch.empty(buffer_size, dtype=dtype, device=device)
            self._comm_buffers[buffer_key] = new_buffer
            return new_buffer[:total_size].view(target_shape).contiguous()

    # ---------- dispatch ----------
    def dispatch(self, dp_x: torch.Tensor, indices: torch.Tensor):
        device = dp_x.device
        cfg = self.cfg

        # Warmup GPU kernels on first call
        if not self._warmup_done:
            self._warmup(device)

        # Vectorized computation of send counts and token mapping
        num_tokens, topk = indices.shape

        # Flatten indices for vectorized processing
        flat_indices = indices.flatten()
        flat_token_ids = torch.arange(num_tokens, device=device).repeat_interleave(topk)
        flat_k_ids = torch.arange(topk, device=device).repeat(num_tokens)

        # Compute destination ranks vectorized
        dst_ranks = flat_indices // self.num_local_experts

        # Use bincount for efficient counting
        send_counts_t = torch.bincount(dst_ranks, minlength=self.world_size).long()

        # Sort by destination rank for efficient gathering
        sort_indices = torch.argsort(dst_ranks)
        sorted_dst_ranks = dst_ranks[sort_indices]
        sorted_token_ids = flat_token_ids[sort_indices]
        sorted_k_ids = flat_k_ids[sort_indices]
        sorted_expert_ids = flat_indices[sort_indices]

        # Gather tokens efficiently
        send_buf = dp_x[sorted_token_ids]

        # Create metadata efficiently
        send_meta = torch.stack([
            sorted_expert_ids,  # global expert id
            torch.full_like(sorted_expert_ids, self.rank),  # source rank
            sorted_token_ids,   # source token id
            sorted_k_ids,       # expert k index
            torch.zeros_like(sorted_expert_ids)  # padding
        ], dim=1)

        # Communication with optimized buffers
        recv_counts_t = self._get_comm_buffer(self.world_size, torch.long, device, 'dispatch_recv_counts')
        dist.all_to_all_single(recv_counts_t, send_counts_t)

        total_recv = recv_counts_t.sum().item()
        if total_recv == 0:
            # Handle empty case
            expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
            expert_x = torch.empty((self.num_local_experts, self.max_recv, cfg.hidden_dim), dtype=cfg.in_dtype, device=device)
            expert_meta = torch.empty((self.num_local_experts, self.max_recv, self.META_DIM), dtype=torch.int32, device=device)
            return expert_num_tokens, expert_x, expert_meta

        recv_buf = self._get_comm_buffer((total_recv, cfg.hidden_dim), cfg.in_dtype, device, 'dispatch_recv_buf')
        recv_meta = self._get_comm_buffer((total_recv, self.META_DIM), torch.int32, device, 'dispatch_recv_meta')

        # All-to-all communication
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
        expert_num_tokens = torch.zeros(self.num_local_experts, dtype=torch.int32, device=device)
        expert_x = torch.empty((self.num_local_experts, self.max_recv, cfg.hidden_dim), dtype=cfg.in_dtype, device=device)
        expert_meta = torch.empty((self.num_local_experts, self.max_recv, self.META_DIM), dtype=torch.int32, device=device)

        if total_recv > 0:
            # Get local expert IDs
            global_eids = recv_meta[:, 0]
            local_eids = global_eids % self.num_local_experts

            # Sort by local expert ID for efficient assignment
            sort_indices = torch.argsort(local_eids)
            sorted_local_eids = local_eids[sort_indices]
            sorted_recv_buf = recv_buf[sort_indices]
            sorted_recv_meta = recv_meta[sort_indices]

            # Count tokens per expert efficiently
            expert_counts = torch.bincount(sorted_local_eids, minlength=self.num_local_experts)
            expert_num_tokens[:] = expert_counts.int()

            # Vectorized position assignment
            if total_recv > 0:
                # Create position indices for each expert
                expert_positions = torch.empty(total_recv, dtype=torch.long, device=device)

                # Use cumsum to get boundaries
                boundaries = torch.cat([
                    torch.tensor([0], device=device),
                    torch.cumsum(expert_counts, dim=0)
                ])

                # Vectorized position assignment
                for i in range(len(boundaries) - 1):
                    start_idx, end_idx = boundaries[i], boundaries[i + 1]
                    if end_idx - start_idx > 0:
                        expert_positions[start_idx:end_idx] = torch.arange(
                            end_idx - start_idx, device=device, dtype=torch.long
                        )

                # High-performance tensor assignment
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

        # Fully vectorized token collection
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

        # Vectorized token collection
        current_pos = 0
        expert_starts = torch.cat([torch.tensor([0], device=device), cumsum_tokens[:-1]])

        for i, expert_id in enumerate(torch.where(valid_mask)[0]):
            cnt = expert_num_tokens[expert_id].item()
            if cnt > 0:
                # Use tensor slicing for efficient copying
                all_tokens[current_pos:current_pos + cnt] = expert_y[expert_id, :cnt]
                all_meta[current_pos:current_pos + cnt] = expert_meta[expert_id, :cnt]
                current_pos += cnt

        # Extract destination ranks efficiently
        dst_ranks = all_meta[:, 1].long()  # source rank becomes destination

        # Use bincount for efficient counting
        send_counts_t = torch.bincount(dst_ranks, minlength=self.world_size).long()

        # Sort by destination rank for efficient gathering
        sort_indices = torch.argsort(dst_ranks)
        send_buf = all_tokens[sort_indices]
        send_meta = all_meta[sort_indices]

        # Communication with optimized buffers
        recv_counts_t = self._get_comm_buffer(self.world_size, torch.long, device, 'combine_recv_counts')
        dist.all_to_all_single(recv_counts_t, send_counts_t)

        total_recv = recv_counts_t.sum().item()
        if total_recv == 0:
            return out_tokens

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

        # Optimized weighted accumulation
        if total_recv > 0:
            src_tokens = recv_meta[:, 2].long()  # source token indices
            src_k = recv_meta[:, 3].long()       # expert k indices

            # Batch weight lookup for efficiency
            token_weights = weights[src_tokens, src_k]

            # Direct computation without unnecessary dtype conversions
            if recv_buf.dtype == out_tokens.dtype and token_weights.dtype == out_tokens.dtype:
                weighted_tokens = recv_buf * token_weights.unsqueeze(-1)
            else:
                # Only convert when necessary for dtype consistency
                weighted_tokens = (recv_buf.to(out_tokens.dtype) *
                                 token_weights.to(out_tokens.dtype).unsqueeze(-1))

            # Check for duplicate indices to choose optimal accumulation method
            unique_tokens = torch.unique(src_tokens)
            if len(unique_tokens) == len(src_tokens):
                # No duplicates - use fastest index_add_
                out_tokens.index_add_(0, src_tokens, weighted_tokens)
            else:
                # Duplicates exist - use scatter_add_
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