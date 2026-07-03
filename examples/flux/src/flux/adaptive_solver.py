"""
Adaptive ODE Solver for FLUX Diffusion Model

This module implements adaptive step-size ODE solvers for efficient FLUX inference.
Inspired by DPM-Solver++ and k-diffusion's adaptive sampling methods.

Author: ICME 2026 Project
Date: 2025-11-18
"""

import torch
from torch import Tensor
from typing import Callable, Tuple, Dict
import math
from chipmunk.util.config import GLOBAL_CONFIG


class PIDStepSizeController:
    """
    PID controller for adaptive step size control.
    Based on k-diffusion's implementation.
    """
    def __init__(self, h_init: float, pcoeff: float = 0.0, icoeff: float = 1.0, 
                 dcoeff: float = 0.0, order: float = 2.0, accept_safety: float = 0.81):
        self.h = h_init
        self.pcoeff = pcoeff
        self.icoeff = icoeff
        self.dcoeff = dcoeff
        self.order = order
        self.accept_safety = accept_safety
        self.errs = []
    
    def propose_step(self, error: float) -> bool:
        """
        Propose whether to accept the current step based on error.
        
        Args:
            error: Normalized error estimate
            
        Returns:
            accept: Whether to accept the step
        """
        # Store error history
        self.errs.append(error)
        
        # Compute step size adjustment factor
        if len(self.errs) == 1:
            # First step: use I controller
            factor = error ** (-self.icoeff / self.order)
        elif len(self.errs) == 2:
            # Second step: use PI controller
            factor = (error ** (-self.icoeff / self.order)) * \
                     (self.errs[-2] / error) ** (self.pcoeff / self.order)
        else:
            # Third+ step: use PID controller
            factor = (error ** (-self.icoeff / self.order)) * \
                     (self.errs[-2] / error) ** (self.pcoeff / self.order) * \
                     (error * self.errs[-3] / (self.errs[-2] ** 2)) ** (self.dcoeff / self.order)
        
        # Clamp factor to reasonable range
        factor = min(max(factor, 0.2), 10.0)
        
        # Update step size
        accept = error <= 1.0
        if accept:
            self.h = self.h * factor
        else:
            self.h = self.h * min(factor, 1.0)
        
        return accept


class AdaptiveFluxSolver:
    """
    Adaptive ODE solver for FLUX diffusion model.
    
    Supports multiple solver orders:
    - order=1: Euler method (first-order)
    - order=2: Heun method (second-order, RK2)
    - order=3: RK3 method (third-order)
    
    Uses adaptive step size control based on local error estimation.
    """
    
    def __init__(self, rtol: float = 0.05, atol: float = 0.0078, order: int = 2,
                 h_init: float = 0.05, use_pid: bool = True,
                 use_grad_norm: bool = False,
                 grad_norm_threshold_high: float = 2.0,
                 grad_norm_threshold_low: float = 0.5,
                 use_mixed_order: bool = False,
                 mixed_order_schedule: list = None,
                 solver_type: str = "heun",
                 use_fixed_steps: bool = False,
                 num_fixed_steps: int = 20):
        """
        Initialize adaptive solver.

        Args:
            rtol: Relative tolerance for error control
            atol: Absolute tolerance for error control
            order: Order of the solver (1, 2, or 3)
            h_init: Initial step size
            use_pid: Whether to use PID controller (vs simple adaptive)
            use_grad_norm: Whether to use gradient norm for step size adjustment
            grad_norm_threshold_high: High threshold for gradient norm (reduce step size)
            grad_norm_threshold_low: Low threshold for gradient norm (increase step size)
            use_mixed_order: Whether to use mixed order strategy
            mixed_order_schedule: List of step indices to use high order (e.g., [0,1,2,3,4,15,16,17,18,19])
            solver_type: Type of solver ("heun" or "dpmsolver++")
            use_fixed_steps: Whether to use fixed number of steps (no adaptive step size)
            num_fixed_steps: Number of fixed steps to use (only when use_fixed_steps=True)
        """
        if order not in [1, 2, 3]:
            raise ValueError(f"Order must be 1, 2, or 3, got {order}")

        if solver_type not in ["heun", "dpmsolver++"]:
            raise ValueError(f"solver_type must be 'heun' or 'dpmsolver++', got {solver_type}")

        self.rtol = rtol
        self.atol = atol
        self.order = order
        self.h_init = h_init
        self.use_pid = use_pid
        self.use_grad_norm = use_grad_norm
        self.grad_norm_threshold_high = grad_norm_threshold_high
        self.grad_norm_threshold_low = grad_norm_threshold_low
        self.use_mixed_order = use_mixed_order
        self.mixed_order_schedule = mixed_order_schedule if mixed_order_schedule else [0, 1, 2, 3, 4, 15, 16, 17, 18, 19]
        self.solver_type = solver_type
        self.use_fixed_steps = use_fixed_steps
        self.num_fixed_steps = num_fixed_steps
        self.nfe = 0  # Number of function evaluations
        self.n_accept = 0  # Number of accepted steps
        self.n_reject = 0  # Number of rejected steps
        self.grad_norm_history = []  # Track gradient norms for analysis
    
    def solve(self,
              img: Tensor,
              model_fn: Callable[[Tensor, float], Tensor],
              t_start: float = 1.0,
              t_end: float = 0.0,
              use_true_step_counter: bool = False) -> Tuple[Tensor, Dict]:
        """
        Solve the ODE from t_start to t_end.

        Args:
            img: Initial latent image at t_start
            model_fn: Function that takes (img, t) and returns velocity prediction
            t_start: Starting time (default: 1.0 for FLUX)
            t_end: Ending time (default: 0.0 for FLUX)
            use_true_step_counter: If True, use true step counter for Chipmunk full step decisions

        Returns:
            img: Final latent image at t_end
            info: Dictionary with statistics (nfe, n_accept, n_reject, steps)
        """
        # Use fixed steps mode if enabled
        if self.use_fixed_steps:
            return self.solve_fixed_steps(img, model_fn, t_start, t_end, use_true_step_counter)

        # Otherwise use adaptive step size
        return self.solve_adaptive(img, model_fn, t_start, t_end, use_true_step_counter)

    def solve_fixed_steps(self,
                          img: Tensor,
                          model_fn: Callable[[Tensor, float], Tensor],
                          t_start: float = 1.0,
                          t_end: float = 0.0,
                          use_true_step_counter: bool = False,
                          return_intermediates: bool = False) -> Tuple[Tensor, Dict]:
        """
        Solve the ODE using fixed number of steps (no adaptive step size).
        This eliminates all rejected steps and provides predictable NFE.

        Args:
            img: Initial latent image at t_start
            model_fn: Function that takes (img, t) and returns velocity prediction
            t_start: Starting time (default: 1.0 for FLUX)
            t_end: Ending time (default: 0.0 for FLUX)
            use_true_step_counter: If True, use true step counter for Chipmunk full step decisions
            return_intermediates: If True, return intermediate latents at each step for convergence analysis

        Returns:
            img: Final latent image at t_end
            info: Dictionary with statistics (nfe, n_accept, n_reject, steps, intermediates)
        """
        # Initialize
        self.nfe = 0
        self.n_accept = self.num_fixed_steps
        self.n_reject = 0
        
        # Storage for intermediate results (for convergence curve analysis)
        intermediates = [] if return_intermediates else None

        # Enable true step counter for Chipmunk if requested
        if use_true_step_counter:
            try:
                from chipmunk.util.layer_counter import singleton as layer_counter
                layer_counter.use_true_step_counter = True
                layer_counter.cur_true_step = 0
                print("Enabled true step counter for Chipmunk full-step decisions")
            except ImportError:
                print("Could not import Chipmunk layer_counter; ignoring use_true_step_counter")
                use_true_step_counter = False

        # Create uniform timesteps
        timesteps = torch.linspace(t_start, t_end, self.num_fixed_steps + 1)

        print(f"Using fixed-step mode: steps={self.num_fixed_steps}, solver_type={self.solver_type}, order={self.order}")

        # Debug: Report Hybrid Solver status
        if self.use_mixed_order:
            print(f"Hybrid solver enabled ({self.solver_type}): switching between Order 1 and Order 2 based on full_step_schedule")
        
        # Track order usage
        order_1_count = 0
        order_2_count = 0

        # Solve with fixed steps
        for i in range(self.num_fixed_steps):
            t = timesteps[i].item()
            t_next = timesteps[i + 1].item()

            # Determine current order based on Mixed Order Strategy (Hybrid Solver)
            current_order = self.order
            if self.use_mixed_order:  # Enable mixed order for all solver types (heun, dpmsolver++)
                # Get full step schedule from config
                # This enables the "Hybrid Order" strategy: 
                # Full Step -> Order 2 (High Precision), Sparse Step -> Order 1 (Robust)
                full_step_schedule = GLOBAL_CONFIG['attn']['full_step_schedule']
                full_step_every = GLOBAL_CONFIG['attn']['full_step_every']
                
                is_full_step = False
                
                # Check explicit schedule
                if full_step_schedule is not None:
                    is_full_step = i in full_step_schedule
                
                # Check periodic schedule (aligns with Chipmunk baseline)
                if not is_full_step and full_step_every is not None and full_step_every > 0:
                    # Chipmunk logic: step_counter < 2 OR step_counter % full_step_every == 0
                    # This means steps 0, 1 are always full steps (for stability)
                    if i < 2 or i % full_step_every == 0:
                        is_full_step = True
                
                if is_full_step:
                    current_order = 2
                    order_2_count += 1
                else:
                    current_order = 1
                    order_1_count += 1
                
                # Debug: Log order for first few and last few steps
                if i < 3 or i >= self.num_fixed_steps - 3 or i % 10 == 0:
                    print(f"  Step {i:2d}: Order {current_order} {'(Full Step)' if is_full_step else '(Sparse Step)'}")
            else:
                # Not using mixed order, just track for consistency
                if current_order == 1:
                    order_1_count += 1
                else:
                    order_2_count += 1

            # Choose solver based on solver_type and current_order (for mixed order support)
            if self.solver_type == "dpmsolver++":
                if current_order == 1:
                    img = self._dpmsolver_first_update(img, model_fn, t, t_next)
                else:  # order == 2
                    img = self._dpmsolver_second_update(img, model_fn, t, t_next)
            else:  # heun/euler
                if current_order == 1:  # Fixed: use current_order instead of self.order
                    img = self._euler_step(img, model_fn, t, t_next)
                elif current_order == 2:
                    img = self._heun_step(img, model_fn, t, t_next)
                else:  # order == 3
                    img = self._rk3_step(img, model_fn, t, t_next)
            
            # Increment true step counter for Chipmunk
            if use_true_step_counter:
                try:
                    from chipmunk.util.layer_counter import singleton as layer_counter
                    layer_counter.increment_true_step()
                except:
                    pass
            
            # Record intermediate result for convergence analysis
            if return_intermediates:
                intermediates.append(img.detach().clone())

        # Print summary
        print("Fixed-step solver finished")
        print(f"   total steps: {self.num_fixed_steps}")
        print(f"   NFE: {self.nfe}")
        if self.use_mixed_order and self.solver_type == "dpmsolver++":
            print(f"   Order 1 (Sparse Steps): {order_1_count} steps -> {order_1_count} NFE")
            print(f"   Order 2 (Full Steps):   {order_2_count} steps -> {order_2_count * 2} NFE")
            print(f"   expected NFE: {order_1_count + order_2_count * 2}")
        print("   rejected steps: 0")

        info = {
            'nfe': self.nfe,
            'n_accept': self.n_accept,
            'n_reject': self.n_reject,
            'steps': self.num_fixed_steps
        }
        if return_intermediates:
            info['intermediates'] = intermediates
        
        return img, info

    def solve_adaptive(self,
                       img: Tensor,
                       model_fn: Callable[[Tensor, float], Tensor],
                       t_start: float = 1.0,
                       t_end: float = 0.0,
                       use_true_step_counter: bool = False) -> Tuple[Tensor, Dict]:
        """
        Solve the ODE from t_start to t_end using adaptive step size.

        Args:
            img: Initial latent image at t_start
            model_fn: Function that takes (img, t) and returns velocity prediction
            t_start: Starting time (default: 1.0 for FLUX)
            t_end: Ending time (default: 0.0 for FLUX)
            use_true_step_counter: If True, use true step counter for Chipmunk full step decisions

        Returns:
            img: Final latent image at t_end
            info: Dictionary with statistics (nfe, n_accept, n_reject, steps)
        """
        # Initialize
        t = t_start
        h = self.h_init
        self.nfe = 0
        self.n_accept = 0
        self.n_reject = 0
        steps = 0

        # Enable true step counter for Chipmunk if requested
        if use_true_step_counter:
            try:
                from chipmunk.util.layer_counter import singleton as layer_counter
                layer_counter.use_true_step_counter = True
                layer_counter.cur_true_step = 0
                print("Enabled true step counter for Chipmunk full-step decisions")
            except ImportError:
                print("Could not import Chipmunk layer_counter; ignoring use_true_step_counter")
                use_true_step_counter = False
        
        # Initialize PID controller if enabled
        if self.use_pid:
            pid = PIDStepSizeController(
                h_init=h,
                pcoeff=0.0,
                icoeff=1.0,
                dcoeff=0.0,
                order=self.order,
                accept_safety=0.81
            )
        
        # Previous state for error estimation
        img_prev = img.clone()
        
        # Main loop
        while t > t_end + 1e-5:
            # Propose next time
            if self.use_pid:
                t_next = max(t_end, t - pid.h)
            else:
                t_next = max(t_end, t - h)
            
            # Determine current order (for mixed order strategy)
            current_order = self.order
            if self.use_mixed_order:
                # Use high order for critical steps, low order for others
                if self.n_accept in self.mixed_order_schedule:
                    current_order = 2  # High order (Heun)
                else:
                    current_order = 1  # Low order (Euler)

            # Compute low-order and high-order estimates
            grad_norm = None  # Initialize gradient norm

            # Choose solver based on solver_type
            if self.solver_type == "dpmsolver++":
                # DPM-Solver++ path
                if current_order == 1:
                    img_low = self._dpmsolver_first_update(img, model_fn, t, t_next)
                    error = 0.0
                    accept = True
                    img_new = img_low
                elif current_order == 2:
                    # Use first-order vs second-order DPM-Solver++
                    img_low = self._dpmsolver_first_update(img, model_fn, t, t_next)
                    img_high = self._dpmsolver_second_update(img, model_fn, t, t_next)
                    error = self._compute_error(img_low, img_high, img_prev)
                    accept = error <= 1.0
                    img_new = img_high if accept else img
                else:  # order == 3
                    # For order=3, use second-order DPM-Solver++ (no third-order implemented yet)
                    img_low = self._dpmsolver_first_update(img, model_fn, t, t_next)
                    img_high = self._dpmsolver_second_update(img, model_fn, t, t_next)
                    error = self._compute_error(img_low, img_high, img_prev)
                    accept = error <= 1.0
                    img_new = img_high if accept else img
            else:
                # Heun method path (original)
                if current_order == 1:
                    # For order=1, use Euler but still compute error for consistency
                    # This avoids torch.compile cache issues when switching between orders
                    img_low = self._euler_step(img, model_fn, t, t_next)
                    # For Order-1, we don't have a higher-order method, so just accept
                    error = 0.0
                    accept = True
                    img_new = img_low
                elif current_order == 2:
                    # Use Euler (order=1) vs Heun (order=2)
                    img_low = self._euler_step(img, model_fn, t, t_next)
                    img_high = self._heun_step(img, model_fn, t, t_next)
                    error = self._compute_error(img_low, img_high, img_prev)
                    accept = error <= 1.0
                    img_new = img_high if accept else img
                else:  # order == 3
                    # Use Heun (order=2) vs RK3 (order=3)
                    img_low = self._heun_step(img, model_fn, t, t_next)
                    img_high = self._rk3_step(img, model_fn, t, t_next)
                    error = self._compute_error(img_low, img_high, img_prev)
                    accept = error <= 1.0
                    img_new = img_high if accept else img
            
            # Update step size
            if self.use_pid and self.order > 1:
                accept = pid.propose_step(error)
                if accept:
                    img_prev = img.clone()
                    img = img_new
                    t = t_next
                    self.n_accept += 1
                    # Increment true step counter for Chipmunk
                    if use_true_step_counter:
                        layer_counter.increment_true_step()
                    # Adjust step size by gradient norm if enabled
                    if self.use_grad_norm and grad_norm is not None:
                        pid.h = self._adjust_step_size_by_grad_norm(pid.h, grad_norm, t, t_end)
                else:
                    self.n_reject += 1
            else:
                if accept:
                    img_prev = img.clone()
                    img = img_new
                    t = t_next
                    self.n_accept += 1
                    # Increment true step counter for Chipmunk
                    if use_true_step_counter:
                        layer_counter.increment_true_step()
                    # Adjust step size by gradient norm if enabled
                    if self.use_grad_norm and grad_norm is not None:
                        h = self._adjust_step_size_by_grad_norm(h, grad_norm, t, t_end)
                    # Simple adaptive: increase step size if error is small
                    elif error < 0.5 and self.order > 1:
                        h = min(h * 1.5, t - t_end)
                else:
                    self.n_reject += 1
                    # Decrease step size if error is large
                    h = h * 0.5
            
            steps += 1
            
            # Safety check: prevent infinite loop
            if steps > 1000:
                print(f"Warning: exceeded 1000 steps, breaking. Current t={t:.4f}")
                break
        
        # Return final image and statistics
        info = {
            'nfe': self.nfe,
            'n_accept': self.n_accept,
            'n_reject': self.n_reject,
            'steps': steps
        }
        
        return img, info
    
    def _euler_step(self, img: Tensor, model_fn: Callable, t: float, t_next: float) -> Tensor:
        """
        Euler method (first-order).

        dx/dt = f(x, t)
        x(t_next) ~= x(t) + (t_next - t) * f(x(t), t)
        """
        pred = model_fn(img, t)
        self.nfe += 1
        return img + (t_next - t) * pred

    def _euler_step_with_grad(self, img: Tensor, model_fn: Callable, t: float, t_next: float) -> tuple:
        """
        Euler method (first-order) that also returns the gradient.

        Returns:
            img_new: New image after Euler step
            grad: Gradient (model prediction) at current state
        """
        grad = model_fn(img, t)
        self.nfe += 1
        img_new = img + (t_next - t) * grad
        return img_new, grad
    
    def _heun_step(self, img: Tensor, model_fn: Callable, t: float, t_next: float) -> Tensor:
        """
        Heun method (second-order, RK2).
        
        k1 = f(x(t), t)
        k2 = f(x(t) + (t_next - t) * k1, t_next)
        x(t_next) ~= x(t) + (t_next - t) * (k1 + k2) / 2
        """
        # First stage
        k1 = model_fn(img, t)
        self.nfe += 1
        
        # Second stage
        img_mid = img + (t_next - t) * k1
        k2 = model_fn(img_mid, t_next)
        self.nfe += 1
        
        # Combine
        return img + (t_next - t) * (k1 + k2) / 2
    
    def _rk3_step(self, img: Tensor, model_fn: Callable, t: float, t_next: float) -> Tensor:
        """
        Third-order Runge-Kutta method (RK3).

        k1 = f(x(t), t)
        k2 = f(x(t) + (t_next - t) * k1 / 2, t + (t_next - t) / 2)
        k3 = f(x(t) + (t_next - t) * (-k1 + 2*k2), t_next)
        x(t_next) ~= x(t) + (t_next - t) * (k1 + 4*k2 + k3) / 6
        """
        dt = t_next - t

        # First stage
        k1 = model_fn(img, t)
        self.nfe += 1

        # Second stage
        t_mid = t + dt / 2
        img_mid1 = img + dt * k1 / 2
        k2 = model_fn(img_mid1, t_mid)
        self.nfe += 1

        # Third stage
        img_mid2 = img + dt * (-k1 + 2 * k2)
        k3 = model_fn(img_mid2, t_next)
        self.nfe += 1

        # Combine
        return img + dt * (k1 + 4 * k2 + k3) / 6

    # ========== DPM-Solver++ Methods (Adapted for FLUX Velocity Field) ==========

    def _dpmsolver_first_update(self, img: Tensor, model_fn: Callable, t: float, t_next: float) -> Tensor:
        """
        DPM-Solver++ first-order update adapted for FLUX's velocity field.

        FLUX uses velocity field v where: dx/dt = v(x, t)
        For linear interpolation: x_t = (1-t) * x_0 + t * x_1
        So: v(x_t, t) = x_1 - x_0 = (x_t - (1-t)*x_0) / t - x_0

        This is equivalent to Euler method for velocity field.
        """
        # Get velocity prediction
        v = model_fn(img, t)
        self.nfe += 1

        # Euler step: x_{t_next} = x_t + (t_next - t) * v
        dt = t_next - t
        img_next = img + dt * v

        return img_next

    def _dpmsolver_second_update(self, img: Tensor, model_fn: Callable, t: float, t_next: float, r1: float = 0.5) -> Tensor:
        """
        DPM-Solver++ second-order update adapted for FLUX's velocity field.

        Uses Heun-like correction with an intermediate point.
        This is similar to RK2 but optimized for the velocity field structure.
        """
        dt = t_next - t

        # First stage: get velocity at t
        v_t = model_fn(img, t)
        self.nfe += 1

        # Predict x at intermediate time t_mid
        t_mid = t + r1 * dt
        img_mid = img + r1 * dt * v_t

        # Second stage: get velocity at t_mid
        v_mid = model_fn(img_mid, t_mid)
        self.nfe += 1

        # Combine predictions with weighted average
        # This is the DPM-Solver++ correction for velocity field
        # Weight the mid-point prediction more heavily
        img_next = img + dt * ((1 - 1/(2*r1)) * v_t + (1/(2*r1)) * v_mid)

        return img_next
    
    def _compute_error(self, img_low: Tensor, img_high: Tensor, img_prev: Tensor) -> float:
        """
        Compute normalized error estimate.

        error = ||img_high - img_low|| / delta
        where delta = max(atol, rtol * max(||img_low||, ||img_prev||))
        """
        # Compute delta (tolerance)
        delta = torch.maximum(
            torch.tensor(self.atol, device=img_low.device),
            self.rtol * torch.maximum(img_low.abs(), img_prev.abs())
        )

        # Compute normalized error
        diff = img_high - img_low
        error_tensor = diff / delta

        # Compute norm (RMS norm)
        error = torch.sqrt(torch.mean(error_tensor ** 2)).item()

        return error

    def _compute_grad_norm(self, grad: Tensor) -> float:
        """
        Compute the RMS norm of the gradient.

        Args:
            grad: Gradient tensor from model prediction

        Returns:
            grad_norm: RMS norm of the gradient
        """
        # Compute RMS norm
        grad_norm = torch.sqrt(torch.mean(grad ** 2)).item()
        return grad_norm

    def _adjust_step_size_by_grad_norm(self, h: float, grad_norm: float, t: float, t_end: float) -> float:
        """
        Adjust step size based on gradient norm.

        Args:
            h: Current step size
            grad_norm: Gradient norm
            t: Current time
            t_end: End time

        Returns:
            h_new: Adjusted step size
        """
        # Store gradient norm for analysis
        self.grad_norm_history.append(grad_norm)

        # Adjust step size based on gradient norm
        if grad_norm > self.grad_norm_threshold_high:
            # High gradient: reduce step size
            h_new = h * 0.7
        elif grad_norm < self.grad_norm_threshold_low:
            # Low gradient: increase step size
            h_new = h * 1.3
        else:
            # Medium gradient: keep step size
            h_new = h

        # Clamp to reasonable range
        h_new = max(min(h_new, t - t_end), 0.001)

        return h_new
