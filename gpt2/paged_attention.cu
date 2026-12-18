// Step 5: paged attention decode kernel.
//
// For each request b and head h, attend the single new query q[b, h, :] over that request's
// cached keys/values, reading them straight from the block pools through the block table
// (no gather copy, no padding, no mask: stop at seq_lens[b]).
//
// Built and imported from Python by paged_attention_ext.py.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// Layouts (all contiguous, row-major):
//   q            [B, num_heads, head_dim]                          float
//   k_pool       [num_blocks, block_size, num_heads, head_dim]     float
//   v_pool       [num_blocks, block_size, num_heads, head_dim]     float
//   block_tables [B, max_blocks]                                   int64  (padded; only the first
//                                                                          ceil(seq_lens[b] / block_size) entries are real)
//   seq_lens     [B]                                               int64  (cached tokens, = cache_pos + 1)
//   out          [B, num_heads, head_dim]                          float
//
// Token t of request b lives in block block_tables[b, t / block_size] at offset t % block_size.
// out[b, h, :] = softmax_t(scale * q[b, h, :] . k_t[h, :]) weighted sum of v_t[h, :], t in [0, seq_lens[b])

// Compile-time sizes for the shared arrays (GPT-2: head_dim 64, context 1024). The wrapper checks
// the inputs fit. Later: template on HEAD_DIM + dynamic shared memory for the scores.
constexpr int HEAD_DIM = 64;
constexpr int MAX_LEN = 1024;
constexpr int V2_DIMS_PER_THREAD = 16;
constexpr int V2_BLOCK_SIZE = 16;      // v2's V loop walks one KV block per iteration (unrolled)

__global__ void paged_attention_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_pool,
    const float* __restrict__ v_pool,
    const int64_t* __restrict__ block_tables,
    const int64_t* __restrict__ seq_lens,
    float* __restrict__ out,
    int max_blocks,
    int block_size,
    int num_heads,
    int head_dim,
    float scale)
{
    // qkt part
    // logical shapes are q: [B, num_heads, head_dim] k: [B, num_heads, L, head_dim] where L is the longest length of a sequence in the batch.
    // kernel is launched with blocks = B*num_heads (1 block per (request, head)), threads = head_dim;
    // each block loops over its request's seq_lens[b] tokens.
    __shared__ float attn_scores[MAX_LEN];
    __shared__ float attn_aggregation_cache[HEAD_DIM];
    __shared__ float max_attn_score;
    __shared__ float shifted_attn_score_sum;

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int batch_index = bid / num_heads;
    int head_index = bid % num_heads;

    int pool_strides[4] = {block_size*num_heads*head_dim, num_heads*head_dim, head_dim, 1};
    int q_strides[3] = {num_heads * head_dim, head_dim, 1};

    int q_offset = batch_index * q_strides[0] + head_index * q_strides[1] + tid;
    float q_val = q[q_offset];          // loaded once, reused for every token
    int seq_len = seq_lens[batch_index];

    for (int i = 0; i < seq_len; i++) {
        int req_block_id = i / block_size;
        int block_id = block_tables[batch_index * max_blocks + req_block_id];
        int block_offset = i % block_size;

        int pool_offset = block_id * pool_strides[0] + block_offset * pool_strides[1] + head_index * pool_strides[2] + tid;
        attn_aggregation_cache[tid] = q_val * k_pool[pool_offset];
        __syncthreads();

        // reduction on the aggregation cache
        for (int stride = HEAD_DIM / 2; stride > 0; stride /=2) {
            if (tid < stride) {
                attn_aggregation_cache[tid] = attn_aggregation_cache[tid] + attn_aggregation_cache[tid + stride];

            }
            __syncthreads();
        }

        if (tid == 0) {
            attn_scores[i] = scale * attn_aggregation_cache[0];
        }

        __syncthreads();
    }

    // perform the softmax
    // 1. max reduction though cache
    float thread_max = -INFINITY;
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        thread_max = fmaxf(thread_max, attn_scores[i]);
    }
    attn_aggregation_cache[tid] = thread_max;

    __syncthreads();

    for (int stride = HEAD_DIM / 2; stride > 0; stride /=2) {
        if (tid < stride) {
            attn_aggregation_cache[tid] = fmaxf(attn_aggregation_cache[tid], attn_aggregation_cache[tid + stride]);

        }
        __syncthreads();
    }

    if (tid == 0) {
        max_attn_score = attn_aggregation_cache[0];
    }
    __syncthreads();   // everyone waits until thread 0 has stored the max

    // subtract the max from all scores for numerically stable softmax
    // exp in place, accumulating this thread's partial sum in a register
    float thread_sum = 0.0f;
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        float e = expf(attn_scores[i] - max_attn_score);
        attn_scores[i] = e;
        thread_sum += e;
    }
    attn_aggregation_cache[tid] = thread_sum;   // every thread writes its slot (idle threads write 0)
    __syncthreads();

    // sum reduction along HEAD_DIM shifted exponentiated sums.
    for (int stride = HEAD_DIM / 2; stride > 0; stride /=2) {
        if (tid < stride) {
            attn_aggregation_cache[tid] = attn_aggregation_cache[tid] + attn_aggregation_cache[tid + stride];

        }
        __syncthreads();
    }

    if (tid == 0) {
        shifted_attn_score_sum = attn_aggregation_cache[0];
    }
    __syncthreads();   

    // divide all attn scores by the sum
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        attn_scores[i] /= shifted_attn_score_sum;
    }

    __syncthreads();

    // perform weighted average with attention scores into V.
    attn_aggregation_cache[tid] = 0.0f;
    for (int i = 0; i < seq_len; i++) {
        int req_block_id = i / block_size;
        int block_id = block_tables[batch_index * max_blocks + req_block_id];
        int block_offset = i % block_size;

        int pool_offset = block_id * pool_strides[0] + block_offset * pool_strides[1] + head_index * pool_strides[2] + tid;

        attn_aggregation_cache[tid] += attn_scores[i] * v_pool[pool_offset];
    }

    __syncthreads();

    // write each head dim to the correct position in out.
    int out_offset = batch_index * q_strides[0] + head_index * q_strides[1] + tid;
    out[out_offset] = attn_aggregation_cache[tid];
}



// ---------------------------------------------------------------------------------------------
// v2: same contract and launch config as v1 (one block per (b, h), 64 threads). It starts as an
// exact copy of v1, so it passes the checks from the start; replace one phase at a time and
// re-run check_paged_attention.py after each.
//   M1  QK^T loop: thread groups, several tokens in flight, shuffle reduction (scalar loads)
//   M2  QK^T loop: float4 loads
//   M3  V loop: several tokens in flight, combine the groups' partial outputs at the end
//   M4  cleanup: register accumulators, divide by the sum once at the end
// ---------------------------------------------------------------------------------------------
__global__ void paged_attention_v2_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_pool,
    const float* __restrict__ v_pool,
    const int64_t* __restrict__ block_tables,
    const int64_t* __restrict__ seq_lens,
    float* __restrict__ out,
    int max_blocks,
    int block_size,
    int num_heads,
    int head_dim,
    float scale)
{
    // qkt part
    // logical shapes are q: [B, num_heads, head_dim] k: [B, num_heads, L, head_dim] where L is the longest length of a sequence in the batch.
    // kernel is launched with blocks = B*num_heads (1 block per (request, head)), threads = head_dim;
    // each block loops over its request's seq_lens[b] tokens.
    __shared__ float attn_scores[MAX_LEN];
    __shared__ float attn_aggregation_cache[HEAD_DIM];
    __shared__ float max_attn_score;
    __shared__ float shifted_attn_score_sum;

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int batch_index = bid / num_heads;
    int head_index = bid % num_heads;

    int pool_strides[4] = {block_size*num_heads*head_dim, num_heads*head_dim, head_dim, 1};
    int q_strides[3] = {num_heads * head_dim, head_dim, 1};

    int q_offset = batch_index * q_strides[0] + head_index * q_strides[1];
    int seq_len = seq_lens[batch_index];

    int group = tid/4;
    int lane = tid%4;

    int first_head_dim = 16*lane;
    float q_reg[V2_DIMS_PER_THREAD];          // before the loop: 16 registers
    #pragma unroll
    for (int d = 0; d < V2_DIMS_PER_THREAD; d++)
        q_reg[d] = q[q_offset + first_head_dim + d];

    for (int i = 0; i < seq_len; i+=16) {
        // the loop bound is uniform across the warp (i < seq_len), so every thread runs every
        // iteration and reaches the shuffles; a group's token may be past the end, though.
        int request_position = i + group;
        bool valid = request_position < seq_len;

        float partial = 0.0f;                 // invalid threads keep 0 and still shuffle it
        if (valid) {
            // only real tokens touch block_tables / k_pool: a position past seq_len can index
            // past this request's blocks and read another request's K
            int req_block_id = request_position / block_size;
            int block_id = block_tables[batch_index * max_blocks + req_block_id];
            int block_offset = request_position % block_size;
            int pool_offset = block_id * pool_strides[0] + block_offset * pool_strides[1] + head_index * pool_strides[2];

            float k_reg[V2_DIMS_PER_THREAD];
            #pragma unroll
            for (int d = 0; d < V2_DIMS_PER_THREAD; d++)
                k_reg[d] = k_pool[pool_offset + first_head_dim + d];
            #pragma unroll
            for (int d = 0; d < V2_DIMS_PER_THREAD; d++)
                partial += q_reg[d] * k_reg[d];
        }

        // TODO(you): combine the group's 4 partials -- outside the if, all 32 lanes must get here
        partial = partial + __shfl_xor_sync(0xffffffff, partial, 0x00000001);
        partial = partial + __shfl_xor_sync(0xffffffff, partial, 0x00000002);

        // only real tokens write: request_position can reach seq_len + 14, past attn_scores[MAX_LEN]
        if (valid && lane == 0) {
            attn_scores[request_position] = scale * partial;
        }
    }
    __syncthreads();   // softmax below reads scores written by other warps

    // perform the softmax
    // 1. max reduction though cache
    float thread_max = -INFINITY;
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        thread_max = fmaxf(thread_max, attn_scores[i]);
    }
    attn_aggregation_cache[tid] = thread_max;

    __syncthreads();

    for (int stride = HEAD_DIM / 2; stride > 0; stride /=2) {
        if (tid < stride) {
            attn_aggregation_cache[tid] = fmaxf(attn_aggregation_cache[tid], attn_aggregation_cache[tid + stride]);

        }
        __syncthreads();
    }

    if (tid == 0) {
        max_attn_score = attn_aggregation_cache[0];
    }
    __syncthreads();   // everyone waits until thread 0 has stored the max

    // subtract the max from all scores for numerically stable softmax
    // exp in place, accumulating this thread's partial sum in a register
    float thread_sum = 0.0f;
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        float e = expf(attn_scores[i] - max_attn_score);
        attn_scores[i] = e;
        thread_sum += e;
    }
    attn_aggregation_cache[tid] = thread_sum;   // every thread writes its slot (idle threads write 0)
    __syncthreads();

    // sum reduction along HEAD_DIM shifted exponentiated sums.
    for (int stride = HEAD_DIM / 2; stride > 0; stride /=2) {
        if (tid < stride) {
            attn_aggregation_cache[tid] = attn_aggregation_cache[tid] + attn_aggregation_cache[tid + stride];

        }
        __syncthreads();
    }

    if (tid == 0) {
        shifted_attn_score_sum = attn_aggregation_cache[0];
    }
    __syncthreads();   

    // divide all attn scores by the sum
    for (int i = tid; i < seq_len; i += HEAD_DIM) {
        attn_scores[i] /= shifted_attn_score_sum;
    }

    __syncthreads();

    // optimized weighted average with attention scores into V, load multiple values from global v in parallel.
    // Each thread owns output dim tid and walks the sequence one KV block (V2_BLOCK_SIZE tokens)
    // per iteration, loading that dim for every token of the block: 16 independent loads in flight.
    float v_dim_acc = 0.0f;
    for (int i = 0; i < seq_len; i += V2_BLOCK_SIZE) {       // i = first token of logical block i / 16
        int block_id = block_tables[batch_index * max_blocks + i / V2_BLOCK_SIZE];
        int block_base = block_id * pool_strides[0] + head_index * pool_strides[2] + tid;

        float v_reg[V2_BLOCK_SIZE];
        #pragma unroll
        for (int d = 0; d < V2_BLOCK_SIZE; d++) {
            // the last block's tail is allocated memory, so loading it is safe; its scores aren't
            v_reg[d] = v_pool[block_base + d * pool_strides[1]];
        }

        #pragma unroll
        for (int d = 0; d < V2_BLOCK_SIZE; d++) {
            if (i + d < seq_len) {   // attn_scores past seq_len are uninitialized shared memory
                v_dim_acc += attn_scores[i + d] * v_reg[d];
            }
        }
    }

    // write each head dim to the correct position in out.
    int out_offset = batch_index * q_strides[0] + head_index * q_strides[1] + tid;
    out[out_offset] = v_dim_acc;
}


// C++ wrapper: checks inputs, allocates the output, launches the given kernel.
// Both kernel versions share this signature, so one wrapper launches either.
using KernelFn = void (*)(const float*, const float*, const float*, const int64_t*, const int64_t*,
                          float*, int, int, int, int, float);

static torch::Tensor run_paged_attention(
    KernelFn kernel,
    torch::Tensor q,
    torch::Tensor k_pool,
    torch::Tensor v_pool,
    torch::Tensor block_tables,
    torch::Tensor seq_lens,
    double scale)
{
    for (auto* t : {&q, &k_pool, &v_pool, &block_tables, &seq_lens}) {
        TORCH_CHECK(t->is_cuda(), "all inputs must be CUDA tensors");
        TORCH_CHECK(t->is_contiguous(), "all inputs must be contiguous");
    }
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k_pool.scalar_type() == torch::kFloat32 &&
                v_pool.scalar_type() == torch::kFloat32, "q, k_pool, v_pool must be float32");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt64 && seq_lens.scalar_type() == torch::kInt64,
                "block_tables and seq_lens must be int64");
    TORCH_CHECK(q.dim() == 3 && k_pool.dim() == 4 && block_tables.dim() == 2 && seq_lens.dim() == 1,
                "expected q [B,H,D], pools [N,BS,H,D], block_tables [B,max_blocks], seq_lens [B]");
    TORCH_CHECK(k_pool.sizes() == v_pool.sizes(), "k_pool and v_pool must have the same shape");

    const int B = q.size(0);
    const int num_heads = q.size(1);
    const int head_dim = q.size(2);
    const int block_size = k_pool.size(1);
    const int max_blocks = block_tables.size(1);
    TORCH_CHECK(k_pool.size(2) == num_heads && k_pool.size(3) == head_dim, "pool heads/head_dim must match q");
    TORCH_CHECK(block_tables.size(0) == B && seq_lens.size(0) == B, "block_tables / seq_lens batch must match q");
    TORCH_CHECK(head_dim == HEAD_DIM, "kernel is compiled for head_dim ", HEAD_DIM, ", got ", head_dim);
    TORCH_CHECK(max_blocks * block_size <= MAX_LEN, "kernel supports up to ", MAX_LEN,
                " cached tokens, got max_blocks * block_size = ", max_blocks * block_size);

    auto out = torch::empty_like(q);

    // one block per (request, head), one thread per head_dim element
    dim3 grid(B * num_heads);
    dim3 block(head_dim);

    // launch on PyTorch's current stream, so it is ordered with the surrounding PyTorch ops
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    kernel<<<grid, block, 0, stream>>>(
        q.data_ptr<float>(),
        k_pool.data_ptr<float>(),
        v_pool.data_ptr<float>(),
        block_tables.data_ptr<int64_t>(),
        seq_lens.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        max_blocks, block_size, num_heads, head_dim, static_cast<float>(scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();   // raises if the launch itself failed (bad config etc.)

    return out;
}

torch::Tensor paged_attention(torch::Tensor q, torch::Tensor k_pool, torch::Tensor v_pool,
                              torch::Tensor block_tables, torch::Tensor seq_lens, double scale) {
    return run_paged_attention(paged_attention_kernel, q, k_pool, v_pool, block_tables, seq_lens, scale);
}

torch::Tensor paged_attention_v2(torch::Tensor q, torch::Tensor k_pool, torch::Tensor v_pool,
                                 torch::Tensor block_tables, torch::Tensor seq_lens, double scale) {
    TORCH_CHECK(k_pool.dim() == 4 && k_pool.size(1) == V2_BLOCK_SIZE,
                "paged_attention_v2 is compiled for block_size ", V2_BLOCK_SIZE);
    return run_paged_attention(paged_attention_v2_kernel, q, k_pool, v_pool, block_tables, seq_lens, scale);
}

// Python binding: exposes both versions on the built module.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attention", &paged_attention,
          "paged attention decode v1 (q, k_pool, v_pool, block_tables, seq_lens, scale) -> out");
    m.def("paged_attention_v2", &paged_attention_v2,
          "paged attention decode v2 (q, k_pool, v_pool, block_tables, seq_lens, scale) -> out");
}
