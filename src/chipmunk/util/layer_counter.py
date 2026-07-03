from ..util.config import GLOBAL_CONFIG

class LayerCounter:
    def __init__(self, num_layers: int, num_sparse_submodules_per_layer: int):
        self.num_layers = num_layers
        self.num_submodules_per_layer = num_sparse_submodules_per_layer
        self.has_mlp_sparsity = False
        self.has_attn_sparsity = False

        self.cur_inference_step = 0  # NFE counter (increments on every model call)
        self.cur_true_step = 0  # True step counter (increments only on accepted steps)
        self.cur_model_invocation_per_step = 0
        self.cur_layer = 0
        self.cur_layer_submodule = 0

        # Flag to use true step counter for full step decisions
        self.use_true_step_counter = False
        
        # Track model calls within a single solver step (for Order-2 support)
        # 0 = first call, 1 = second call, etc.
        self.model_call_within_step = 0
        
        # Flag to indicate indices were already computed in this solver step
        # (so second call in Order-2 should reuse them)
        self.indices_computed_this_step = False

    @staticmethod
    def build_for_layer(is_mlp_sparse: bool = False, is_attn_sparse: bool = False):
        old_layer_num = singleton.num_layers
        singleton.num_layers += 1
        if is_attn_sparse and not singleton.has_attn_sparsity:
            singleton.has_attn_sparsity = True
            singleton.num_submodules_per_layer += 1
        if is_mlp_sparse and not singleton.has_mlp_sparsity:
            singleton.has_mlp_sparsity = True
            singleton.num_submodules_per_layer += 1
        return old_layer_num, singleton

    def should_do_full_mlp_step(self):
        step_counter = self.cur_true_step if self.use_true_step_counter else self.cur_inference_step
        return step_counter % GLOBAL_CONFIG['mlp']['full_step_every'] == 0

    def should_do_full_attn_step(self):
        step_counter = self.cur_true_step if self.use_true_step_counter else self.cur_inference_step
        manual_full_step_schedule = GLOBAL_CONFIG['attn']['full_step_schedule']
        if manual_full_step_schedule is not None:
            return step_counter in manual_full_step_schedule
        else:
            return step_counter < 2 or step_counter % GLOBAL_CONFIG['attn']['full_step_every'] == 0

    def increment_true_step(self):
        """
        Increment true step counter (called by adaptive solver when accepting a step).
        This is separate from NFE counter (cur_inference_step).
        """
        self.cur_true_step += 1
        # Reset model call counter and indices flag for next step
        self.model_call_within_step = 0
        self.indices_computed_this_step = False
        # Logging removed for performance optimization (5-10% speedup)
    
    def mark_model_call_start(self):
        """Called at the start of each model call within a solver step."""
        pass  # No action needed at start
    
    def mark_model_call_end(self):
        """Called at the end of each model call within a solver step."""
        self.model_call_within_step += 1
    
    def mark_indices_computed(self):
        """Mark that indices have been computed in this solver step."""
        self.indices_computed_this_step = True
    
    def should_skip_index_computation(self):
        """
        Check if we should skip index computation.
        Returns True if indices were already computed in this solver step.
        """
        return self.use_true_step_counter and self.indices_computed_this_step

    def increment(self):
        # Current coordinate to be returned
        cur_coord = (self.cur_inference_step, self.cur_layer, self.cur_layer_submodule)

        # Increment coordinate
        self.cur_layer_submodule += 1
        if self.cur_layer_submodule == self.num_submodules_per_layer:
            self.cur_layer_submodule = 0
            self.cur_layer += 1
            if self.cur_layer == self.num_layers:
                self.cur_layer = 0
                self.cur_model_invocation_per_step += 1
                if self.cur_model_invocation_per_step == GLOBAL_CONFIG['num_model_invocations_per_inference_step']:
                    self.cur_model_invocation_per_step = 0
                    self.cur_inference_step += 1

        # REMOVED: Auto-reset logic that conflicts with adaptive solver
        # The auto-reset was based on GLOBAL_CONFIG['steps'] which is 50 (default)
        # But adaptive solver may have only 8 steps, causing premature reset
        # Now reset() is only called manually in cli.py after generation completes

        return cur_coord
    
    def reset(self):
        self.cur_inference_step = 0
        self.cur_true_step = 0
        self.cur_layer = 0
        self.cur_layer_submodule = 0
        self.cur_model_invocation_per_step = 0
        self.model_call_within_step = 0
        self.indices_computed_this_step = False

    def get_cur_coord(self):
        return (self.cur_inference_step, self.cur_layer, self.cur_layer_submodule)
    
    def __repr__(self) -> str:
        return f"LayerCounter(cur_inference_step={self.cur_inference_step}/{GLOBAL_CONFIG['steps']}, cur_true_step={self.cur_true_step}, cur_layer={self.cur_layer}/{self.num_layers}, cur_layer_submodule={self.cur_layer_submodule}/{self.num_submodules_per_layer}, cur_model_invocation_per_step={self.cur_model_invocation_per_step}/{GLOBAL_CONFIG['num_model_invocations_per_inference_step']})"

singleton = LayerCounter(0, 0)
