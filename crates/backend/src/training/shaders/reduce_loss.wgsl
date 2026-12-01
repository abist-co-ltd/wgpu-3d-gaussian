// This pass runs after each loss producer and before the partials are reused.
const WORKGROUP_SIZE: u32 = 256u;

struct ColorTrainingStats {
    loss: f32,
};

@group(0) @binding(0)
var<storage, read> loss_partials: array<f32>;
@group(0) @binding(1)
var<storage, read_write> stats: ColorTrainingStats;

var<workgroup> loss_scratch: array<f32, 256>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(local_invocation_index) local_index: u32) {
    var sum = 0.0;
    for (var i = local_index; i < arrayLength(&loss_partials); i += WORKGROUP_SIZE) {
        sum += loss_partials[i];
    }
    loss_scratch[local_index] = sum;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
        if local_index < stride {
            loss_scratch[local_index] += loss_scratch[local_index + stride];
        }
        workgroupBarrier();
    }
    // Exactly one workgroup is dispatched. L1 and DSSIM are accumulated in order.
    if local_index == 0u {
        stats.loss += loss_scratch[0];
    }
}
